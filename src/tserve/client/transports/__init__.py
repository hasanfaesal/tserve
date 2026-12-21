"""Transports used by ``Client``.

``BaseTransport`` is the ABC. ``HttpTransport`` is the default
``Client`` constructs. ``GrpcTransport`` needs the ``grpc`` extra, so
it is not re-exported here; import it from
``tserve.client.transports.grpc``.

See Also
--------
tserve.client.transports.base.BaseTransport
    Abstract interface for forecast and status calls.
tserve.client.transports.http.HttpTransport
    HTTP implementation.
"""

from tserve.client.transports.base import BaseTransport
from tserve.client.transports.http import HttpTransport

__all__ = ["BaseTransport", "HttpTransport"]
