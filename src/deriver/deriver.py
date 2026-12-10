import logging
import time
from typing import Any

from nanoid import generate as generate_nanoid

from src import crud
from src.config import ConfiguredModelSettings, settings
from src.crud import vector_pack
from src.crud.representation import RepresentationManager
from src.crud.subject_keys import subject_vocabulary
from src.crud.temporal_facts import apply_temporal_backlog, more_work_pending
from src.dependencies import tracked_db
from src.exceptions import EmptyRepresentationError, RepresentationSaveError
from src.llm import HonchoLLMCallResponse, honcho_llm_call
from src.llm.types import LLMTelemetryContext, degraded_response_parse_class
from src.models import Message
from src.schemas import ResolvedConfiguration
from src.telemetry import prometheus_metrics
from src.telemetry.events import RepresentationCompletedEvent, emit
from src.telemetry.events.llm import CallPurpose
from src.telemetry.logging import accumulate_metric, log_performance_metrics
from src.telemetry.prometheus.metrics import (
    DeriverComponents,
    DeriverTaskTypes,
    TokenTypes,
)
from src.telemetry.sentry import with_sentry_transaction
from src.utils.config_helpers import get_configuration
from src.utils.representation import (
    PromptRepresentation,
    Representation,
    deriver_response_model,
)
from src.utils.retryable_errors import is_retryable_error
from src.utils.tokens import estimate_tokens, track_deriver_input_tokens

from .prompts import (
    estimate_deriver_prompt_tokens,
    format_deriver_message,
    minimal_deriver_prompt,
)
from .verify import earlier_messages, verify_due, verify_explicit, verify_pending

logger = logging.getLogger(__name__)


def _get_deriver_model_config() -> ConfiguredModelSettings:
    return settings.DERIVER.MODEL_CONFIG


@with_sentry_transaction("minimal_deriver_batch", op="deriver")
async def process_representation_tasks_batch(
    messages: list[Message],
    message_level_configuration: ResolvedConfiguration | None,
    *,
    observers: list[str],
    observed: str,
    queue_item_message_ids: list[int],
    session_id: str | None = None,
    queue_item_ids: list[int] | None = None,
    hit_batch_token_cap: bool = False,
    was_flush_enabled: bool = False,
    batch_max_tokens: int = 0,
) -> None:
    """
    Process messages with minimal overhead - single LLM call, save to multiple collections.

    Args:
        messages: List of messages to process (includes interleaving context).
        message_level_configuration: Optional configuration override.
        observers: List of observer peer IDs (collections to save to).
        observed: The observed peer ID.
        queue_item_message_ids: Message IDs from queue items being processed
        session_id: Canonical Session.id from the queue, resolved if not provided.
        queue_item_ids: Queue rows that triggered this batch, when available.
        hit_batch_token_cap: queue batcher clamped this batch to fit
        was_flush_enabled: DERIVER.FLUSH_ENABLED snapshot at batch time
        batch_max_tokens: DERIVER.REPRESENTATION_BATCH_TARGET_INPUT_TOKENS snapshot
    """
    if not messages:
        return

    overall_start = time.perf_counter()

    messages.sort(key=lambda x: x.id)
    latest_message = messages[-1]
    earliest_message = messages[0]

    # Reuse the queue's canonical session ID, resolving it for direct/legacy callers.
    # TODO: this appears to be a very rare edge case coming out of `get_queue_item_batch` in queue_manager.py,
    # possible that we can remove this and require configuration to come through with the payload.
    if message_level_configuration is None or session_id is None:
        async with tracked_db("minimal_deriver.get_config") as db:
            session = await crud.get_session(
                db, latest_message.session_name, latest_message.workspace_name
            )
            session_id = session.id
            if message_level_configuration is None:
                message_level_configuration = get_configuration(
                    None,
                    session,
                    await crud.get_workspace(
                        db, workspace_name=latest_message.workspace_name
                    ),
                )

    # Skip if disabled
    if message_level_configuration.reasoning.enabled is False:
        return

    custom_instructions = message_level_configuration.reasoning.custom_instructions

    accumulate_metric(
        f"minimal_deriver_{latest_message.id}_{observed}",
        "starting_message_id",
        earliest_message.id,
        "id",
    )
    accumulate_metric(
        f"minimal_deriver_{latest_message.id}_{observed}",
        "ending_message_id",
        latest_message.id,
        "id",
    )

    formatted_messages = "\n".join(
        format_deriver_message(
            idx, msg.peer_name, observed, msg.created_at, msg.content
        )
        for idx, msg in enumerate(messages)
    )
    prompt_message_ids = [msg.public_id for msg in messages]

    # Track token usage - count only tokens from messages being processed
    prompt_tokens = estimate_deriver_prompt_tokens(custom_instructions)
    queue_item_message_ids_set = set(queue_item_message_ids)
    messages_tokens = sum(
        msg.token_count for msg in messages if msg.id in queue_item_message_ids_set
    )
    track_deriver_input_tokens(
        task_type=DeriverTaskTypes.INGESTION,
        components={
            DeriverComponents.PROMPT: prompt_tokens,
            DeriverComponents.MESSAGES: messages_tokens,
        },
    )

    # Build prompt
    agreements = settings.DERIVER.AGREEMENTS_ENABLED
    # Each fact gets a subject key; the peer's known keys are offered.
    subject_keys = settings.DERIVER.SUBJECT_KEYS
    known_subjects: list[str] | None = None
    if subject_keys:
        try:
            known_subjects = await subject_vocabulary(
                latest_message.workspace_name,
                observers[0] if observers else observed,
                observed,
            )
        except Exception:  # noqa: BLE001 - the batch runs with no known keys
            logger.warning("subject keys: vocabulary not read", exc_info=True)
            known_subjects = []
    # At L1 and L2 the deriver also sees the session's earlier messages, only to settle who "she" is
    # or which amount or date an earlier message gave.
    level = settings.DERIVER.INFERENCE_LEVEL
    earlier = ""
    if level in ("L1", "L2") and settings.DERIVER.CONTEXT_MESSAGES:
        try:
            from src.deriver.verify import earlier_messages  # noqa: PLC0415

            before = await earlier_messages(
                latest_message.workspace_name,
                earliest_message.session_name,
                earliest_message.id,
                n=settings.DERIVER.CONTEXT_MESSAGES,
            )
            earlier = "\n".join(
                format_deriver_message(f"e{i + 1}", m.peer_name, observed, m.created_at, m.content)
                for i, m in enumerate(before)
            )
        except Exception:  # noqa: BLE001 - the batch runs without the earlier messages
            logger.warning("deriver: earlier messages not read", exc_info=True)
    prompt = minimal_deriver_prompt(
        peer_id=observed,
        messages=formatted_messages,
        custom_instructions=custom_instructions,
        agreements=agreements,
        subjects=known_subjects,
        level=level,
        earlier=earlier,
    )

    context_prep_duration = (time.perf_counter() - overall_start) * 1000
    accumulate_metric(
        f"minimal_deriver_{latest_message.id}_{observed}",
        "context_preparation",
        context_prep_duration,
        "ms",
    )

    # validation on settings means max_tokens will always be > 0
    base_model_config = _get_deriver_model_config()
    max_tokens = base_model_config.max_output_tokens or settings.LLM.DEFAULT_MAX_TOKENS
    model_config = base_model_config

    message_ids = [m.id for m in messages if m.peer_name == observed]

    def refuse_degraded_empty(response: HonchoLLMCallResponse[Any]) -> None:
        """Raise inside the retried call so a truncated or filtered empty
        consumes an attempt and reaches the fallback model."""
        if not message_ids:
            return
        content = response.content
        if not isinstance(content, PromptRepresentation):
            # A provider refusal comes back as its text, not the model.
            parse_class = "content_filtered"
        elif content.explicit or getattr(content, "agreements", None):
            return
        else:
            parse_class = degraded_response_parse_class(response)
            if parse_class is None:
                return
        raise EmptyRepresentationError.for_prompt(
            prompt,
            parse_class=parse_class,
            finish_reasons=response.finish_reasons,
            output_tokens=response.output_tokens,
        )

    # Single LLM call
    trace_id = generate_nanoid()
    llm_start = time.perf_counter()
    response = await honcho_llm_call(
        model_config=model_config,
        prompt=prompt,
        max_tokens=max_tokens,
        response_model=deriver_response_model(agreements, subject_keys),
        json_mode=True,
        max_input_tokens=settings.DERIVER.MAX_INPUT_TOKENS,
        enable_retry=True,
        retry_attempts=3,
        validate_response=refuse_degraded_empty,
        trace_name="minimal_deriver",
        telemetry=LLMTelemetryContext(
            workspace_name=latest_message.workspace_name,
            session_id=session_id,
            call_purpose=CallPurpose.DERIVER_REPRESENTATION.value,
            parent_category="representation",
            agent_type="deriver",
            observers=observers,
            observed=observed,
            source_message_ids=[
                m.public_id for m in messages if m.id in queue_item_message_ids_set
            ],
            queue_item_ids=queue_item_ids or [],
            track_name="Minimal Deriver",
            trace_id=trace_id,
            span_id=trace_id,
            custom_instructions=custom_instructions,
        ),
    )
    llm_duration = (time.perf_counter() - llm_start) * 1000

    accumulate_metric(
        f"minimal_deriver_{latest_message.id}_{observed}",
        "llm_call_duration",
        llm_duration,
        "ms",
    )
    # Token counts of the call that answered (the provider's, not an estimate), so
    # the compact PERFORMANCE line carries the ingest cost. Earlier failed attempts
    # of a retried call are not in them.
    for name, value in (
        ("input_tokens", response.input_tokens),
        ("output_tokens", response.output_tokens),
        ("cache_read_input_tokens", response.cache_read_input_tokens),
    ):
        accumulate_metric(
            f"minimal_deriver_{latest_message.id}_{observed}", name, value, "tokens"
        )

    # Prometheus metrics
    if settings.METRICS.ENABLED:
        prometheus_metrics.record_deriver_tokens(
            count=response.output_tokens,
            task_type=DeriverTaskTypes.INGESTION.value,
            token_type=TokenTypes.OUTPUT.value,
            component=DeriverComponents.OUTPUT_TOTAL.value,
        )

    # Convert to Representation and save
    observations = Representation.from_prompt_representation(
        response.content,
        message_ids,
        prompt_message_ids,
        latest_message.session_name,
        latest_message.created_at,
    )

    # Check each new fact against the messages it cites (verify.py).
    verify_stats = None
    grouped = settings.DERIVER.VERIFY_GROUP_MIN > 0
    if settings.DERIVER.VERIFY_ENABLED and observations.explicit and message_ids:
        earlier = []
        try:
            if not grouped:  # grouped: the later call reads its own window
                earlier = await earlier_messages(
                    latest_message.workspace_name,
                    earliest_message.session_name,
                    earliest_message.id,
                )
        except Exception:  # noqa: BLE001 - the check runs on the batch alone
            logger.warning("fact verify: earlier messages not read", exc_info=True)
            earlier = []
        verified, verify_stats = await verify_explicit(
            observations.explicit,
            messages,
            earlier=earlier,
            observed=observed,
            workspace_name=latest_message.workspace_name,
            observer=observers[0] if observers else None,
            call=not grouped,
        )
        observations.explicit = verified
        log_performance_metrics(
            "fact_verify",
            f"{latest_message.id}_{observed}",
            [
                ("facts", verify_stats.facts, "count"),
                ("kept", verify_stats.kept, "count"),
                ("repaired", verify_stats.repaired, "count"),
                ("dropped", verify_stats.dropped, "count"),
                ("pending", verify_stats.pending, "count"),
                ("input_tokens", verify_stats.input_tokens, "tokens"),
                ("output_tokens", verify_stats.output_tokens, "tokens"),
                *(
                    (f"kind_{k}", v, "count")
                    for k, v in sorted(verify_stats.kinds.items())
                ),
            ],
        )

    agg_representation_result = crud.CreateDocumentsResult()
    successful_observer_count = 0
    save_errors: list[tuple[str, Exception]] = []
    if observations.is_empty() or not message_ids:
        logger.warning(
            "Deriver generated zero observations for messages %s:%s in %s/%s! "
            + "(finish_reasons=%s, output_tokens=%d)",
            earliest_message.id,
            latest_message.id,
            latest_message.workspace_name,
            latest_message.session_name,
            response.finish_reasons,
            response.output_tokens,
        )
    else:
        # Save to all observer collections
        for observer in observers:
            representation_manager = RepresentationManager(
                workspace_name=latest_message.workspace_name,
                observer=observer,
                observed=observed,
            )

            try:
                representation_result = (
                    await representation_manager.save_representation(
                        observations,
                        message_ids,
                        latest_message.session_name,
                        latest_message.created_at,
                        message_level_configuration,
                    )
                )
                agg_representation_result.exact_dup_existing_count += (
                    representation_result.exact_dup_existing_count
                )
                agg_representation_result.exact_dup_in_batch_count += (
                    representation_result.exact_dup_in_batch_count
                )
                agg_representation_result.semantic_dup_rejected_count += (
                    representation_result.semantic_dup_rejected_count
                )
                agg_representation_result.semantic_dup_replaced_count += (
                    representation_result.semantic_dup_replaced_count
                )
                successful_observer_count += 1
            except Exception as e:  # noqa: BLE001
                logger.exception(
                    "Failed to save representation for observer %s", observer
                )
                save_errors.append((observer, e))

    # Facts a failed verify call left pending, checked once the call works.
    if (
        settings.DERIVER.VERIFY_ENABLED
        and successful_observer_count
        and verify_stats is not None
        and (grouped or not verify_stats.pending)
    ):
        for observer in observers:
            try:
                if grouped and not await verify_due(
                    latest_message.workspace_name, observer, observed
                ):
                    continue
                pending_stats = await verify_pending(
                    latest_message.workspace_name, observer, observed
                )
                if pending_stats is not None:
                    log_performance_metrics(
                        "fact_verify_pending",
                        f"{latest_message.id}_{observer}_{observed}",
                        [
                            ("facts", pending_stats.facts, "count"),
                            ("kept", pending_stats.kept, "count"),
                            ("repaired", pending_stats.repaired, "count"),
                            ("dropped", pending_stats.dropped, "count"),
                            ("still_pending", pending_stats.pending, "count"),
                            ("input_tokens", pending_stats.input_tokens, "tokens"),
                            ("output_tokens", pending_stats.output_tokens, "tokens"),
                        ],
                    )
            except Exception:  # noqa: BLE001
                logger.exception(
                    "fact verify pending pass failed for %s/%s", observer, observed
                )

    # sam-temporal: date the new conclusions and close the ones they contradict, once per
    # backlog: while more work for this peer waits in the queue, the batch that leaves
    # nothing waiting does it (crud/temporal_facts.py). A failure leaves them pending
    # (recorded_at NULL); the next batch retries them.
    defer = False
    if successful_observer_count:
        try:
            defer = await more_work_pending(
                latest_message.workspace_name,
                observed=observed,
                session_name=latest_message.session_name,
                queue_item_ids=queue_item_ids,
            )
        except Exception:  # noqa: BLE001
            logger.exception(
                "temporal backlog check failed; running the temporal step now"
            )
    if successful_observer_count and not defer:
        for observer in observers:
            try:
                temporal_result = await apply_temporal_backlog(
                    latest_message.workspace_name, observer=observer, observed=observed
                )
                if temporal_result.llm_calls:
                    # Own PERFORMANCE line so the supersede call counts in ingest cost.
                    log_performance_metrics(
                        "temporal_supersede",
                        f"{latest_message.id}_{observer}_{observed}",
                        [
                            ("input_tokens", temporal_result.input_tokens, "tokens"),
                            ("output_tokens", temporal_result.output_tokens, "tokens"),
                            ("closed", temporal_result.closed, "count"),
                        ],
                    )
            except Exception:  # noqa: BLE001
                logger.exception(
                    "temporal step failed for %s/%s; conclusions stay pending",
                    observer,
                    observed,
                )

    # sam-temporal: fold this pass's writes into the member packs recall reads.
    if successful_observer_count:
        await vector_pack.fold_after_write(latest_message.workspace_name, list(observers), observed)

    # Log metrics
    overall_duration = (time.perf_counter() - overall_start) * 1000
    accumulate_metric(
        f"minimal_deriver_{latest_message.id}_{observed}",
        "total_processing_time",
        overall_duration,
        "ms",
    )

    total_observations = len(observations.explicit) + len(observations.deductive)
    accumulate_metric(
        f"minimal_deriver_{latest_message.id}_{observed}",
        "observation_count",
        total_observations,
        "count",
    )

    if settings.DERIVER.LOG_OBSERVATIONS:
        # Log messages fed into deriver
        accumulate_metric(
            f"minimal_deriver_{latest_message.id}_{observed}",
            "messages",
            formatted_messages,
            "blob",
        )
        # Log actual observations created as blob metrics
        accumulate_metric(
            f"minimal_deriver_{latest_message.id}_{observed}",
            "explicit_observations",
            "\n".join(f" • {obs}" for obs in observations.explicit),
            "blob",
        )

    log_performance_metrics("minimal_deriver", f"{latest_message.id}_{observed}")

    # token-breakdown fields derived from messages + cap snapshots.
    queued_message_count = len(queue_item_message_ids)
    prompt_message_count = len(messages)
    prompt_message_tokens = sum(msg.token_count for msg in messages)
    extra_context_message_count = max(prompt_message_count - queued_message_count, 0)
    extra_context_tokens = max(prompt_message_tokens - messages_tokens, 0)

    # Data-quality invariants. Best-effort — telemetry never bleeds into the
    # deriver path — but log loudly when violated so analytics alerting catches
    # silent estimator failures (provider tokenization drift, scaffold helper
    # returning 0) at the source instead of as drift in BigQuery later.
    if response.input_tokens < messages_tokens:
        logger.warning(
            "token-breakdown invariant violated: response.input_tokens (%d) < messages_tokens (%d) for observed=%s, latest=%s — provider tokenization drift or wrong messages_tokens computation?",
            response.input_tokens,
            messages_tokens,
            observed,
            latest_message.public_id,
        )
    if prompt_tokens <= 0:
        logger.warning(
            "prompt_scaffold_tokens estimated as %d for observed=%s, latest=%s — estimate_deriver_prompt_tokens may have failed silently",
            prompt_tokens,
            observed,
            latest_message.public_id,
        )

    # Emit telemetry event
    emit(
        RepresentationCompletedEvent(
            workspace_name=latest_message.workspace_name,
            session_name=latest_message.session_name,
            observed=observed,
            run_id=trace_id,
            queue_items_processed=len(queue_item_message_ids),
            earliest_message_id=earliest_message.public_id,
            latest_message_id=latest_message.public_id,
            message_count=len(messages),
            explicit_conclusion_count=len(observations.explicit),
            context_preparation_ms=context_prep_duration,
            llm_call_ms=llm_duration,
            total_duration_ms=overall_duration,
            input_tokens=messages_tokens,
            total_input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            # additive fields
            queued_message_count=queued_message_count,
            prompt_message_count=prompt_message_count,
            prompt_message_tokens=prompt_message_tokens,
            extra_context_message_count=extra_context_message_count,
            extra_context_tokens=extra_context_tokens,
            prompt_scaffold_tokens=prompt_tokens,
            custom_instructions_tokens=estimate_tokens(custom_instructions),
            custom_instructions_source=message_level_configuration.reasoning.custom_instructions_source,
            batch_max_tokens=batch_max_tokens,
            max_input_tokens=settings.DERIVER.MAX_INPUT_TOKENS,
            was_flush_enabled=was_flush_enabled,
            hit_batch_token_cap=hit_batch_token_cap,
            hit_input_token_cap=response.hit_input_token_cap,
            observer_count=successful_observer_count,
            exact_dup_existing_count=agg_representation_result.exact_dup_existing_count,
            exact_dup_in_batch_count=agg_representation_result.exact_dup_in_batch_count,
            semantic_dup_rejected_count=agg_representation_result.semantic_dup_rejected_count,
            semantic_dup_replaced_count=agg_representation_result.semantic_dup_replaced_count,
            failed_observer_count=len(save_errors),
        )
    )

    retryable = next(
        (exc for _, exc in save_errors if is_retryable_error(exc)),
        None,
    )
    if retryable is not None:
        raise retryable
    if save_errors and successful_observer_count == 0:
        details = "; ".join(
            f"{observer}: {exc.__class__.__name__}: {exc}"
            for observer, exc in save_errors
        )
        raise RepresentationSaveError(
            f"save_representation failed for all {len(save_errors)} observer(s): "
            + details
        ) from save_errors[0][1]
