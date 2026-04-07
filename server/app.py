from __future__ import annotations

from fastapi import FastAPI, Query

from env.customer_support_env import CustomerSupportTicketEnv
from models.core import SupportAction, SupportObservation

try:
    from openenv.core.env_server.http_server import create_app

    app = create_app(
        CustomerSupportTicketEnv,
        SupportAction,
        SupportObservation,
        env_name="saas_support_ticket_env",
    )
except Exception:
    env = CustomerSupportTicketEnv()
    app = FastAPI(title="SaaS Support Ticket OpenEnv", version="0.1.0")

    @app.get("/")
    def root() -> dict[str, str]:
        return {"env": env.env_name, "status": "running"}

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/tasks")
    def tasks() -> dict[str, list[str]]:
        return {"tasks": env.available_tasks()}

    @app.post("/reset")
    def reset(task_name: str = Query(default="easy_billing_proration")) -> dict:
        observation = env.reset(task_name=task_name)
        return observation.model_dump()

    @app.post("/step")
    def step(action: SupportAction) -> dict:
        observation, reward, done, info = env.step(action)
        return {
            "observation": observation.model_dump(),
            "reward": reward,
            "done": done,
            "info": info,
        }

    @app.get("/state")
    def state() -> dict:
        return env.state().model_dump()


def main() -> None:
    import uvicorn

    uvicorn.run("server.app:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()
