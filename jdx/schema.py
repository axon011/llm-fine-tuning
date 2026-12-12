"""The nine output fields. One place, so training, scoring and the API cannot drift apart."""

STRING_FIELDS = ["title", "company", "location", "work_model", "seniority", "salary", "language"]
LIST_FIELDS = ["required_skills", "nice_to_have"]
FIELDS = ["title", "company", "location", "work_model", "seniority",
          "required_skills", "nice_to_have", "salary", "language"]

WORK_MODELS = ["remote", "hybrid", "on-site", "flexible", ""]
SENIORITIES = ["entry-level", "mid-level", "senior", ""]

assert sorted(FIELDS) == sorted(STRING_FIELDS + LIST_FIELDS)
