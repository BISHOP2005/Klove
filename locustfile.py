"""
Load test — run: locust -f locustfile.py --host=http://localhost:8000
"""

from locust import HttpUser, task, between


class ValidatorUser(HttpUser):
    wait_time = between(1, 3)

    @task(3)
    def analyze_idea(self):
        self.client.post(
            "/analyze-idea",
            json={
                "idea": "AI-powered SaaS platform for automated customer support using NLP",
                "use_cache": True,
            },
        )

    @task(1)
    def health(self):
        self.client.get("/health")

    @task(1)
    def metrics(self):
        self.client.get("/metrics/live")
