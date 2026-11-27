"""OpenTelemetry tracing.

Spans are always created through the OTel API (a no-op unless a provider is installed).
`configure_tracing` installs one: OTLP when OTEL_EXPORTER_OTLP_ENDPOINT is set, console
when RAGKB_TRACE_CONSOLE=1, nothing otherwise.
"""

import os

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

tracer = trace.get_tracer("ragkb")


def configure_tracing(service_name: str = "ragkb") -> None:
    exporter = None
    if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise RuntimeError("Install the 'otlp' extra to export traces over OTLP") from exc
        exporter = OTLPSpanExporter()
    elif os.getenv("RAGKB_TRACE_CONSOLE") == "1":
        exporter = ConsoleSpanExporter()
    if exporter is None:
        return
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
