"""Exercise the same HTTP handler and durable queue without opening a port."""

from io import BytesIO
import json
from uuid import uuid4
from wsgiref.util import setup_testing_defaults

from collection import ROOT, registry
from platform_api import create_app
from platform_jobs import Jobs


def run():
    state = ROOT / "platform-state" / f"probe-{uuid4().hex}"
    adapters = registry()
    app = create_app(state, adapters)

    def call(method, path, payload=None):
        env, status = {}, []
        setup_testing_defaults(env)
        body = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else b""
        env.update(REQUEST_METHOD=method, PATH_INFO=path, CONTENT_TYPE="application/json",
                   CONTENT_LENGTH=str(len(body)), **{"wsgi.input": BytesIO(body)})
        output = app(env, lambda code, headers: status.append(code))
        return int(status[0].split()[0]), json.loads(b"".join(output))

    status, submitted = call("POST", "/v1/jobs", {"simulator": "mujoco", "robot_id": "g2crsb90d",
                             "instruction": "用 G2 右臂把手机放进开口手机盒，生成一条轨迹。",
                             "scenes": ["1"], "execute": False})
    if status != 202:
        raise RuntimeError(f"Job admission returned {status}: {submitted}")
    queue = Jobs(state)
    with queue.worker():
        if not queue.run_next(adapters):
            raise RuntimeError("No submitted job in the isolated platform queue")
    status, read = call("GET", submitted["status_url"])
    result = read["result"]
    if status != 200 or result["status"] != "prepared" or result["goal"] != "phone_in_box":
        raise RuntimeError(f"Unexpected platform result: {read}")
    print(json.dumps({"passed": True, "submission_http_code": 202, "result_http_code": status,
                      "native_job_id": read["native_job_id"], "goal": result["goal"]}, ensure_ascii=False))


if __name__ == "__main__":
    run()
