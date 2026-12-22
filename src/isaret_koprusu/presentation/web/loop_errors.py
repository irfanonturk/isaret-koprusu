"""Keep expected Windows socket-close callbacks out of application error logs."""

from contextlib import contextmanager


@contextmanager
def handle_client_disconnects(loop):
    previous = loop.get_exception_handler()

    def handler(current_loop, context):
        error = context.get("exception")
        if (
            isinstance(error, ConnectionResetError)
            and getattr(error, "winerror", None) == 10054
            and "_ProactorBasePipeTransport._call_connection_lost" in context.get("message", "")
        ):
            return
        if previous is not None:
            previous(current_loop, context)
        else:
            current_loop.default_exception_handler(context)

    loop.set_exception_handler(handler)
    try:
        yield
    finally:
        if loop.get_exception_handler() is handler:
            loop.set_exception_handler(previous)
