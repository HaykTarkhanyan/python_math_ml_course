"""The language model: one function for a sentence, one for a filled-in form."""
from interview_app import config, shared

LANGUAGES = {
    "en": "English",
    "hy": "Armenian. Address the candidate as Դուք, never as դու. Keep the names of ML terms in English, in Latin letters "
          "(overfitting, recall), as Armenian engineers do",
}


def ask_model(messages, user, what, max_tokens, interview_id=None, **options):
    """One call, paid by this user. `what` names its price limit in config.MAX_COST."""
    with shared.budget.paying(user, what, interview_id) as bill:
        reply = shared.client.chat.completions.create(model=config.MODEL, messages=messages, max_tokens=max_tokens, **options)
        if not reply.choices:               # OpenRouter reports a host's failure this way, with status 200
            raise RuntimeError("the reply has no choices")
        bill.cost = reply.usage.cost
        return reply.choices[0].message.content


def fill_in(form, messages, user, what, max_tokens, interview_id=None):
    """Like ask_model, but the reply is a `form`: a Pydantic class. A reply that does not fit is an error, never a guess."""
    schema = {"name": form.__name__, "strict": True, "schema": form.model_json_schema()}
    reply = ask_model(messages, user, what, max_tokens, interview_id,
                      response_format={"type": "json_schema", "json_schema": schema},
                      extra_body={"provider": {"require_parameters": True}})        # only hosts that know such forms
    return form.model_validate_json(reply)
