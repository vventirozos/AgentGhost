"""One reader for a JSON request body (§5AO).

Every route that takes JSON reads it here, so a body a client can send is answered
with a 400 that names the fault, never a bare 500 from a handler that assumed a shape:
a body that is not an object, ``NaN``/``Infinity`` (which no later ``JSONResponse`` can
write back), a number that overflows, a lone surrogate (which cannot be stored as
UTF-8), nesting past the parser's depth.
"""

import json
import math

from fastapi import HTTPException
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute


class BadBody(HTTPException):
    """A request body (or header) this API does not take: a 400. An `HTTPException`, so a
    router mounted on any FastAPI app answers it; `create_app` adds the answer shape the
    chat clients read (`bad_body_response`)."""

    def __init__(self, message: str):
        super().__init__(status_code=400, detail=message)
        self.message = message


def _no_constant(name):
    raise BadBody(f"{name} is not a JSON number this API takes")


def _finite_float(text):
    v = float(text)
    if not math.isfinite(v):
        raise BadBody(f"the number {text[:24]} is out of range")
    return v


#: no route takes a value nested deeper; a deeper one that parses cannot be written back
#: (a validation answer quotes its input)
MAX_DEPTH = 256        # a tool schema nests two levels per property; the parser itself stops near 1000


def _deeper_than(value, limit: int) -> bool:
    stack = [(value, 1)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, dict):
            children = node.values()
        elif isinstance(node, list):
            children = node
        else:
            continue
        if depth > limit:
            return True
        stack.extend((c, depth + 1) for c in children if isinstance(c, (dict, list)))
    return False


def parse_json(raw: bytes):
    """The value of a JSON body, or `BadBody`."""
    try:
        text = raw.decode("utf-8-sig")       # a leading byte-order mark is not part of the value
    except UnicodeDecodeError:
        raise BadBody("the body is not UTF-8") from None
    try:
        value = json.loads(text, parse_constant=_no_constant, parse_float=_finite_float)
    except BadBody:
        raise
    except RecursionError:
        raise BadBody("the body is nested too deeply") from None
    except ValueError as e:              # JSONDecodeError, and an integer past the digit limit
        raise BadBody(f"invalid JSON: {e}") from None
    if _deeper_than(value, MAX_DEPTH):
        raise BadBody("the body is nested too deeply")
    if "\\ud" in text or "\\uD" in text:
        # an escaped lone surrogate is valid JSON and cannot be written as UTF-8
        try:
            json.dumps(value, ensure_ascii=False).encode("utf-8")
        except UnicodeEncodeError:
            raise BadBody("the body holds half of a surrogate pair") from None
        except RecursionError:
            raise BadBody("the body is nested too deeply") from None
    return value


def scrub_json(value):
    """In place: what `parse_json` refuses, made storable, for JSON this agent wrote itself
    (a saved scratchpad may hold a NaN): a non-finite number becomes null, a lone surrogate
    the replacement character. Returns the value (a scalar is returned changed)."""
    def fix(v):
        if isinstance(v, float) and not math.isfinite(v):
            return None
        if isinstance(v, str):
            try:
                v.encode("utf-8")
            except UnicodeEncodeError:
                return v.encode("utf-8", "replace").decode("utf-8")
        return v

    stack = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for k in list(node):
                v = fix(node[k])
                k2 = fix(k)
                if k2 is not k:
                    del node[k]
                node[k2] = v
                if isinstance(v, (dict, list)):
                    stack.append(v)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                node[i] = v = fix(v)
                if isinstance(v, (dict, list)):
                    stack.append(v)
    return fix(value)


async def read_json_object(request, *, optional: bool = False) -> dict:
    """The request's JSON object. ``optional``: an EMPTY body reads as ``{}`` (a route
    whose body only narrows what it does); a body that is present must still be an
    object."""
    raw = await request.body()
    if not raw.strip():
        if optional:
            return {}
        raise BadBody("the body is empty: a JSON object is expected")
    value = parse_json(raw)
    if not isinstance(value, dict):
        raise BadBody("the body must be a JSON object")
    return value


def flag(body: dict, name: str, default: bool = False) -> bool:
    """A boolean field. Only ``true``/``false`` (or absent/null): the string "false" was
    read as true."""
    v = body.get(name)
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    raise BadBody(f"{name} must be true or false")


def bad_body_response(_request, exc: BadBody) -> JSONResponse:
    return JSONResponse({"error": {"message": exc.message, "type": "InvalidRequestBody"}},
                        status_code=400)


class StrictJSONRoute(APIRoute):
    """For routes whose body is a pydantic model: FastAPI parses that body itself, before
    any dependency runs, and a ``NaN`` in it came back as a bare 500 (the 422 that quotes
    the input cannot be written). The body goes through `parse_json` first."""

    def get_route_handler(self):
        inner = super().get_route_handler()

        async def handler(request):
            raw = await request.body()          # kept on the request: the model parse reads it again
            if raw.strip() and "json" in (request.headers.get("content-type") or "application/json").lower():
                parse_json(raw)
            return await inner(request)

        return handler
