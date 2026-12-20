from importlib.resources import files

from pydantic import BaseModel


class Skill(BaseModel):
    name: str
    description: str
    triggers: list[str]
    intents: list[str]
    steps: list[str]
    tools: list[str]


class SkillLoader:
    @staticmethod
    def load():
        folder = files("adaptive_rag.skills").joinpath("definitions")
        return [
            Skill.model_validate_json(p.read_text(encoding="utf8"))
            for p in sorted(folder.iterdir(), key=lambda i: i.name)
            if p.name.endswith(".json")
        ]


class SkillMatcher:
    def __init__(self):
        self.skills = SkillLoader.load()

    def match(self, q, intent):
        for skill in sorted(
            self.skills,
            key=lambda s: {
                "order_cancellation": 0,
                "return_handling": 1,
                "order_tracking": 2,
                "product_recommend": 3,
            }[s.name],
        ):
            if any(t.casefold() in q.casefold() for t in skill.triggers):
                return skill
        return next((s for s in self.skills if intent in s.intents), None)
