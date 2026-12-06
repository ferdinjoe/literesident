"""Performance profiling, benchmarking, and bounded-context tuning."""

from literesident.performance.benchmark import (
    AggregateMetrics,
    BenchmarkPrompt,
    BenchmarkReport,
    BenchmarkRun,
    ShardSnapshot,
    aggregate_runs,
    run_benchmark,
)
from literesident.performance.bottleneck import (
    BottleneckAssessment,
    BottleneckInputs,
    BottleneckKind,
    assess_bottleneck,
)
from literesident.performance.clock import ProcessorPerformanceCounter
from literesident.performance.context_optimizer import (
    ContextOptimization,
    ContextOptimizer,
    ContextPolicy,
    DocumentPlan,
    DocumentSegment,
    compress_chunk,
    compress_chunks,
    plan_document,
    segment_document,
)
from literesident.performance.hardware import (
    AccelerationCapability,
    CpuInfo,
    GraphicsDeviceInfo,
    HardwareProfiler,
    HardwareReport,
    MemoryModuleInfo,
    StorageDeviceInfo,
)
from literesident.performance.sampler import ResourceSampler, SamplerSummary

__all__ = [
    "AccelerationCapability",
    "AggregateMetrics",
    "BenchmarkPrompt",
    "BenchmarkReport",
    "BenchmarkRun",
    "BottleneckAssessment",
    "BottleneckInputs",
    "BottleneckKind",
    "ContextOptimization",
    "ContextOptimizer",
    "ContextPolicy",
    "CpuInfo",
    "DocumentPlan",
    "DocumentSegment",
    "GraphicsDeviceInfo",
    "HardwareProfiler",
    "HardwareReport",
    "MemoryModuleInfo",
    "ProcessorPerformanceCounter",
    "ResourceSampler",
    "SamplerSummary",
    "ShardSnapshot",
    "StorageDeviceInfo",
    "aggregate_runs",
    "assess_bottleneck",
    "compress_chunk",
    "compress_chunks",
    "plan_document",
    "run_benchmark",
    "segment_document",
]