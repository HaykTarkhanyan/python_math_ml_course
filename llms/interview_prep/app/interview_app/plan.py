"""The plan of a live interview: which step comes next, and when the feedback is due.

There is no sound and no network in this file, only the rules. The model asks for the next step through a tool, and what it gets is
decided here. Try it alone:

    plan = Plan([QUESTIONS["overfitting"]], "en")
    plan.next_step()        # "not yet": the candidate has not answered the greeting
    plan.candidate_said()
    plan.next_step()        # the first step: the candidate's project
"""
from interview_app import config

STEPS = {                                   # the steps around the questions
    "project": "Ask them to tell you shortly about a machine learning project they have done. Ask one or two questions about it.",
    "their question": "Ask whether they have a question for you, and answer it shortly. {who_answers} "
                      "Do not say goodbye yet: call next_step, the feedback comes after this.",
    "feedback": "Give honest feedback in three or four sentences: what was good, with an example from this conversation, and what to study. "
                "Then thank them and say goodbye. This is the last thing you say.",
}
WITHOUT_A_JOB = """This is a practice interview: there is no company, no team and no later answer. If they ask about those, say so,
and say what is usual in such jobs instead."""
WITH_A_JOB = """Answer as somebody who works at the company, but only from the text you have about it. What the text does not say, you do not
know: say that this is a practice interview, and that it is a good question for the real one."""
NOT_YET = """This step is not done. If you have not asked yet, ask now. If you have asked, say nothing and wait for the answer.
If they have just answered, react to it and call next_step again."""


class Plan:
    def __init__(self, questions, language, lines=(), with_job=False):
        """`lines` is what was said before the connection broke. A new interview has none."""
        self.questions = {question["id"]: question for question in questions}
        asked = [line["question_id"] for line in lines if line["question_id"]]
        waiting = [i for i in self.questions if i not in asked]
        self.steps = [*([] if lines else ["project"]), *waiting, "their question", "feedback"]        # still to come

        self.language = language
        self.who_answers = WITH_A_JOB if with_job else WITHOUT_A_JOB
        self.step = {"step": "greeting"}                         # the one we are in, as the model got it
        self.question_id = asked[-1] if asked else None          # the question we are talking about, if any
        self.answered = False                                    # has the candidate said anything since this step, or since the last question?
        self.spoke_last = None

    # ------------------------------------------------------------ what happens in the conversation
    def interviewer_said(self, words):
        self.spoke_last = "interviewer"
        if "?" in words or "՞" in words:
            self.answered = False

    def candidate_said(self):
        self.spoke_last = "candidate"
        self.answered = True

    def nobody_answers(self):
        self.answered = True                                     # no answer is an answer too: the next step may come

    # ------------------------------------------------------------ what comes next
    def next_step(self):
        # the model likes to ask and to go on in the same breath, or to take two steps at once
        if not self.answered:
            return {"step": "not yet", "do": NOT_YET, "the step": self.step}
        return self.take(self.steps.pop(0) if self.steps else "feedback")

    def skip_to_feedback(self):
        """Time or money is up, or the candidate wants to leave: whatever is still in the plan is dropped."""
        talking_about = self.question_id
        self.steps = []
        self.take("feedback")
        self.question_id = talking_about                         # an answer that is being given right now still belongs to its question
        return self.step

    def take(self, name):
        self.answered = False
        if name in STEPS:
            self.question_id = None
            self.step = {"step": name, "do": STEPS[name].format(who_answers=self.who_answers)}
        else:
            self.question_id = name
            self.step = {
                "step": "a question",
                "question": self.questions[name]["question"][self.language],
                "a good answer contains": self.questions[name]["points"]["en"],
            }
        return self.step

    # ------------------------------------------------------------ the end
    @property
    def at_the_end(self):
        return self.step["step"] == "feedback"

    def feedback_is_due(self, quiet):
        """After the candidate's own question the model likes to say goodbye by itself. `quiet`: nobody has spoken for so many seconds."""
        if self.step["step"] != "their question" or self.spoke_last != "interviewer":
            return False
        return quiet > (config.QUIET_BEFORE_FEEDBACK if self.answered else config.SILENCE_SECONDS)
