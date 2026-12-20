from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class PredictRequest(_message.Message):
    __slots__ = ("time", "target", "fh", "model", "quantiles", "past", "future", "static")
    TIME_FIELD_NUMBER: _ClassVar[int]
    TARGET_FIELD_NUMBER: _ClassVar[int]
    FH_FIELD_NUMBER: _ClassVar[int]
    MODEL_FIELD_NUMBER: _ClassVar[int]
    QUANTILES_FIELD_NUMBER: _ClassVar[int]
    PAST_FIELD_NUMBER: _ClassVar[int]
    FUTURE_FIELD_NUMBER: _ClassVar[int]
    STATIC_FIELD_NUMBER: _ClassVar[int]
    time: str
    target: _containers.RepeatedScalarFieldContainer[str]
    fh: int
    model: str
    quantiles: _containers.RepeatedScalarFieldContainer[float]
    past: bytes
    future: bytes
    static: bytes
    def __init__(self, time: _Optional[str] = ..., target: _Optional[_Iterable[str]] = ..., fh: _Optional[int] = ..., model: _Optional[str] = ..., quantiles: _Optional[_Iterable[float]] = ..., past: _Optional[bytes] = ..., future: _Optional[bytes] = ..., static: _Optional[bytes] = ...) -> None: ...

class PredictResponse(_message.Message):
    __slots__ = ("model", "request_id", "predictions", "quantiles")
    MODEL_FIELD_NUMBER: _ClassVar[int]
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    PREDICTIONS_FIELD_NUMBER: _ClassVar[int]
    QUANTILES_FIELD_NUMBER: _ClassVar[int]
    model: str
    request_id: str
    predictions: bytes
    quantiles: bytes
    def __init__(self, model: _Optional[str] = ..., request_id: _Optional[str] = ..., predictions: _Optional[bytes] = ..., quantiles: _Optional[bytes] = ...) -> None: ...

class HealthRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class HealthError(_message.Message):
    __slots__ = ("code", "message")
    CODE_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    code: str
    message: str
    def __init__(self, code: _Optional[str] = ..., message: _Optional[str] = ...) -> None: ...

class HealthResponse(_message.Message):
    __slots__ = ("status", "error")
    STATUS_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    status: str
    error: HealthError
    def __init__(self, status: _Optional[str] = ..., error: _Optional[_Union[HealthError, _Mapping]] = ...) -> None: ...

class ModelsRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class ModelInfo(_message.Message):
    __slots__ = ("id", "executor", "source")
    ID_FIELD_NUMBER: _ClassVar[int]
    EXECUTOR_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    id: str
    executor: str
    source: str
    def __init__(self, id: _Optional[str] = ..., executor: _Optional[str] = ..., source: _Optional[str] = ...) -> None: ...

class ModelsResponse(_message.Message):
    __slots__ = ("models",)
    MODELS_FIELD_NUMBER: _ClassVar[int]
    models: _containers.RepeatedCompositeFieldContainer[ModelInfo]
    def __init__(self, models: _Optional[_Iterable[_Union[ModelInfo, _Mapping]]] = ...) -> None: ...

class StatsRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class MemoryStats(_message.Message):
    __slots__ = ("cpu_rss_mb", "gpu_mb")
    CPU_RSS_MB_FIELD_NUMBER: _ClassVar[int]
    GPU_MB_FIELD_NUMBER: _ClassVar[int]
    cpu_rss_mb: float
    gpu_mb: float
    def __init__(self, cpu_rss_mb: _Optional[float] = ..., gpu_mb: _Optional[float] = ...) -> None: ...

class LatencySummary(_message.Message):
    __slots__ = ("count", "total", "mean", "fastest", "slowest")
    COUNT_FIELD_NUMBER: _ClassVar[int]
    TOTAL_FIELD_NUMBER: _ClassVar[int]
    MEAN_FIELD_NUMBER: _ClassVar[int]
    FASTEST_FIELD_NUMBER: _ClassVar[int]
    SLOWEST_FIELD_NUMBER: _ClassVar[int]
    count: int
    total: float
    mean: float
    fastest: float
    slowest: float
    def __init__(self, count: _Optional[int] = ..., total: _Optional[float] = ..., mean: _Optional[float] = ..., fastest: _Optional[float] = ..., slowest: _Optional[float] = ...) -> None: ...

class RequestCounts(_message.Message):
    __slots__ = ("total", "ok", "failed")
    TOTAL_FIELD_NUMBER: _ClassVar[int]
    OK_FIELD_NUMBER: _ClassVar[int]
    FAILED_FIELD_NUMBER: _ClassVar[int]
    total: int
    ok: int
    failed: int
    def __init__(self, total: _Optional[int] = ..., ok: _Optional[int] = ..., failed: _Optional[int] = ...) -> None: ...

class ModelStats(_message.Message):
    __slots__ = ("executor", "load_s", "warmup_s", "requests", "latency_s")
    EXECUTOR_FIELD_NUMBER: _ClassVar[int]
    LOAD_S_FIELD_NUMBER: _ClassVar[int]
    WARMUP_S_FIELD_NUMBER: _ClassVar[int]
    REQUESTS_FIELD_NUMBER: _ClassVar[int]
    LATENCY_S_FIELD_NUMBER: _ClassVar[int]
    executor: str
    load_s: float
    warmup_s: float
    requests: RequestCounts
    latency_s: LatencySummary
    def __init__(self, executor: _Optional[str] = ..., load_s: _Optional[float] = ..., warmup_s: _Optional[float] = ..., requests: _Optional[_Union[RequestCounts, _Mapping]] = ..., latency_s: _Optional[_Union[LatencySummary, _Mapping]] = ...) -> None: ...

class StatsResponse(_message.Message):
    __slots__ = ("uptime_s", "memory", "models")
    class ModelsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: ModelStats
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[ModelStats, _Mapping]] = ...) -> None: ...
    UPTIME_S_FIELD_NUMBER: _ClassVar[int]
    MEMORY_FIELD_NUMBER: _ClassVar[int]
    MODELS_FIELD_NUMBER: _ClassVar[int]
    uptime_s: float
    memory: MemoryStats
    models: _containers.MessageMap[str, ModelStats]
    def __init__(self, uptime_s: _Optional[float] = ..., memory: _Optional[_Union[MemoryStats, _Mapping]] = ..., models: _Optional[_Mapping[str, ModelStats]] = ...) -> None: ...
