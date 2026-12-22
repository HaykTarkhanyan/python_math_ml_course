# Plan: video 15, Cloud AI platforms

**Status:** research and plan, 2026-12-22. Nothing built, no account opened, no paid call made. Six choices are open
(Q101-Q106, below). Outline: `15_cloud_platforms_OUTLINE.md`. Plan page: `llms/TWO_STREAMS_PROPOSAL.html`, node `bc`.
Decisions behind it: DECISIONS #132 (the session exists, right before shipping), #110 (OpenRouter with the `openai`
SDK stays the default client), #116 (no record/replay layer).

All web facts were read on 2026-12-22 from the page named in brackets, for example [A1]; the list is at the end.
"Docs" means the vendor's own page. Anything I could not confirm is under "Not verified".

## The short version

1. **AWS Bedrock is the only one of the three that a student without a bank card can probably use for this class.**
   Since the new sign-up of autumn 2026, most new AWS customers need no payment method, get $100 of credit at once, and
   cannot be charged until they upgrade; Bedrock is on that plan [A1, A2, A3]. Armenia is on the list and gets the
   Stockholm region [A4]. The `gpt-oss` models need no Marketplace subscription, the step for which AWS requires a
   payment method [A24]; that they therefore work without a card is my reading, not a test.
2. **One thing can break that, and only a test can settle it.** In spring 2026 several users reported that new
   accounts had a Bedrock quota of 0, so the first request failed, one of them in Stockholm [A15, A16]. An AWS
   moderator called it expected for new accounts. I found no report from after the new sign-up, good or bad, except
   one tutorial of 23 Oct 2026 in which a new account calls a Bedrock model [A17].
3. **The instructor's Google trial credit does not pay for Google's AI platform.** The trial started on 19 Nov 2026;
   Google excludes the platform for trials started on or after 16 Nov 2026 [G1]. Partner models were already excluded.
   Cloud Run is not on the exclusion list, so the credit can still pay for a deploy.
4. **"Content filters on by default" is true for Azure only.** Google's newer Gemini models have the adjustable filters
   off by default, and Bedrock applies none until you attach a guardrail. The session has to compare defaults, not
   assume them.
5. **All three speak the `openai` SDK we already use.** The base URL, the key (or a function that returns a token) and
   the model name change. The version in `ma` (2.6.1) already accepts a function as `api_key` (checked in the
   installed source).
6. **One model is sold on all three and on OpenRouter: `gpt-oss-120b`.** That makes a fair price comparison possible.

## Why this session, and one caution about the numbers

In the job snapshot of 2026-10-28, 74 core Armenian postings name Azure 46 times, AWS 45 and GCP 44. I recounted the
same file: 52 of the 74 name at least one cloud, 41 name all three, and **35 of those 52 are from one company
(EPAM)**. By company it is 7, 7 and 6 of 23. So the postings do not favour one platform; they ask for "a cloud". This
supports teaching the shared ideas with one platform in depth. In the 78 global LLM postings the order is Azure 39,
AWS 38, GCP 28.

## Comparison

### Names, SDK, endpoint

| | Microsoft | AWS | Google |
|---|---|---|---|
| Name now | Microsoft Foundry; the OpenAI models are "Azure OpenAI in Microsoft Foundry Models" [M1, M2] | Amazon Bedrock | Gemini platform (before: Gemini Enterprise Agent Platform; before that Vertex AI) [G1] |
| OpenAI-style endpoint | yes: `https://RESOURCE.openai.azure.com/openai/v1/`, no `api-version` needed [M2] | yes: `https://bedrock-runtime.REGION.amazonaws.com/openai/v1` (recommended) or `bedrock-mantle` [A5] | yes: `https://aiplatform.googleapis.com/v1/projects/PROJECT/locations/global/endpoints/openapi` [G2] |
| Key works with the `openai` SDK | yes | yes, a Bedrock API key [A5, A6] | no: only a Google login token, which lives 1 hour [G2] |
| Model name you send | the name of your deployment [M2] | `openai.gpt-oss-120b-1:0` [A7] | `openai/gpt-oss-120b-maas` [G3] |

### Getting in: card, Armenia, credit

| | Microsoft | AWS | Google |
|---|---|---|---|
| Free account | $200 for 30 days [M3] | $100 at once, up to $100 more for small tasks (one of them is trying Bedrock); the plan ends after 6 months or when the credit is gone [A1, A8] | $300 for 90 days, **not usable for the AI platform** on trials from 16 Nov 2026 [G1] |
| Card needed | yes, credit or debit, not prepaid; $1 hold [M3, M4] | not for most new customers; "In some cases, we may request" one [A1] | yes [G1] |
| Armenia | listed [M4] | listed, region Stockholm (`eu-north-1`) [A4] | the billing country list did not settle it (not verified) |
| Who is excluded | previous free-account users | anyone who has or had an AWS account [A1] | previous paying or trial users [G1] |
| Student programme | Azure for Students: $100 for 12 months, no card, university e-mail, full-time students 18+. Its terms exclude "professional trainings from for-profit organizations" [M5] | AWS Educate: no card, free labs [A9]; whether it gives Bedrock API access is not verified | 200 lab credits on Google Skills [G4]; not API access as far as the page says |
| No-card route | Azure for Students only | the Free plan | "Express mode": Gmail account, new customers, 90 days free, no card; keys only, Google's own SDK, a short model list (Gemini 2.5 at 10 requests a minute) [G5] |

A fourth route, not a cloud platform: the Gemini API in Google AI Studio has a free tier, works with the `openai` SDK,
and lists Armenia [G6]. It has keys but none of the roles and regions this session is about. It is a fallback for homework.
Outside the EEA, Switzerland and the UK, Google may use free-tier text to improve its products [G7].

### Quota on a new account

| | What the docs say |
|---|---|
| Microsoft | Free and student subscriptions are "Tier 0": `gpt-4.1-mini` 200,000 tokens and 200 requests a minute, `o4-mini` 100,000 and 100, `text-embedding-3-small`; `gpt-5-mini` is listed at 0. No increases until you move to pay-as-you-go [M6] |
| AWS | Default for `gpt-oss-120b`: 100,000,000 tokens and 10,000 requests a minute [A10]. "The quotas that apply to your account might be lower" for new accounts [A11]. User reports of 0: see risk 1 |
| Google | No fixed quota for Gemini: a shared pool, with priority by spend over the last 30 days. When it is busy you get a 429 [G8] |

### Where the text is processed, and what is kept

| | Microsoft | AWS | Google | OpenRouter |
|---|---|---|---|---|
| Anywhere in the world | Global deployment (default advice) [M7] | "global" inference profiles | `global` endpoint, no promise about the country [G9] | default: the provider it picks |
| Inside the EU | Data Zone deployment [M7] | in-region call; `gpt-oss-120b` runs in Stockholm, Frankfurt, Ireland and others [A7] | `eu` endpoint for Gemini and Claude; `gpt-oss-120b` has no EU option [G9] | `eu.openrouter.ai`, Business and Enterprise plans only [O2] |
| Training on your text | no, without permission [M8] | not shared with model makers [A12] | restricted by the service terms [G10] | depends on the provider |
| Kept for abuse checks | flagged samples may be stored for review [M8] | per model. `gpt-oss`: not on the list of stored models. Other OpenAI models: flagged traffic up to 30 days. Claude Opus 5.6 and Fable: all traffic up to 30 days. A `none` mode exists [A12, A13] | prompt logging for abuse monitoring; caching up to 24 h [G10] | depends on the provider |

### Filters on by default

| | Default | Can it change | Armenian |
|---|---|---|---|
| Microsoft | **On.** Hate, violence, sexual, self-harm blocked from "medium" up, on input and output; jailbreak detection on; attacks hidden in documents: **off** [M9] | your own guardrail with other thresholds; switching harm filters to "annotate only" on outputs needs approval [M10] | not among the 8 languages the filters were trained and tested on [M9] |
| AWS | **None** until you attach a guardrail (own object, own price: $0.15 per 1,000 text units, a unit is up to 1,000 characters) [A14] | everything is your choice | Standard tier: "supported" (tested, not tuned). Classic tier: English, French, Spanish only [A18] |
| Google | Adjustable filters **off** for `gemini-3.5-flash` and later; child-abuse material and sensitive personal data always blocked [G11] | four categories, thresholds per request | not checked |

Worth a frame: Microsoft's own examples of "medium" violence include "Historical references to genocide and the
Holocaust without endorsement or glorification" [M9], and medium is blocked by default. Read literally, a history
app about 1915 could be blocked on Azure out of the box. This is a reading of the docs, not a result. The notebook
measures it.

### Price of the same model, `gpt-oss-120b`, dollars per 1M tokens

| Where | Input | Output | Source |
|---|---|---|---|
| OpenRouter, cheapest provider | 0.03 | 0.15 | [O1] |
| Google, global | 0.09 | 0.36 | [G12], same on [O1] |
| Bedrock, Stockholm | 0.15 | 0.60 | AWS price list, published 2026-12-22 [A19]; same for US Bedrock on [O1] |
| Azure, global | 0.15 | 0.60 | Azure retail price API [M11] |
| Azure, EU data zone | 0.165 | 0.66 | [M11] |

So Bedrock is 5 times the cheapest OpenRouter price on input and 4 times on output, for the same open weights. The cheap
providers list 4-bit, which is how OpenAI trained and tested this model [O4], so that alone is no sign of a worse copy.
Pinned to Bedrock, OpenRouter charges the same as Bedrock. OpenRouter adds 5.5% (at least $0.80) when you buy
credit by card, not per request [O3]. A closed model is the other pattern: `gpt-4.1-mini` is 0.40 / 1.60 on both Azure
(global) and OpenRouter [M11, O1].

### Without a key: roles

| | Steps |
|---|---|
| Microsoft | give your user or the app's identity the role "Cognitive Services User" on the resource (up to 5 minutes to take effect); in code, `DefaultAzureCredential` and `get_bearer_token_provider(...)` passed as `api_key` [M2, M12] |
| AWS | a role with `bedrock:InvokeModel`, limited to the models you name; in code, `provide_token()` from `aws-bedrock-token-generator` as `api_key` (a token lasts up to 12 hours); on Lambda the function's role is picked up by itself [A6, A20] |
| Google | role "Agent Platform User" (`roles/aiplatform.user`); in code, `google.auth.default()` and its token as `api_key` [G2, G13] |

### Budget: alert or stop?

| | Alert only | Real stop |
|---|---|---|
| Microsoft | Cost Management budgets: "your consumption isn't stopped" [M13] | the spending limit on free and student accounts (services are disabled) [M14]; Foundry cost controls, preview: requests get a 429 at the limit, GPT models only [M15] |
| AWS | AWS Budgets, refreshed up to 3 times a day, 8-12 hours apart [A21] | the Free plan itself: no charges, the account closes when the credit is gone [A1]; "spend limits" on the paid plan of the new sign-up: minimum $20 a month, pauses the project [A22] |
| Google | budgets in "alerts only" mode [G14] | spend caps, generally available since 31 Oct 2026, for the AI platform, the Gemini API, Cloud Run and Cloud Run functions: pauses new usage within minutes, per project and service, monthly; not instant, the overrun is billed [G15, G16] |

### Deleting everything afterwards

| | |
|---|---|
| Microsoft | delete the resource group: it removes everything inside [M16] |
| AWS | delete API keys and roles; or close the project in AWS Settings, then the management account (can be reopened for 90 days) [A23] |
| Google | shut down the project; fully deleted after 30 days [G17] |

## Open choices

**Q101 - Which platform?**
1. *(recommended)* **Bedrock in depth, the other two in comparison tables, and one Azure run by the instructor for the
   default filter.** Bedrock is the only door students can probably open without a card; Azure is the only one with
   filters on by default. Cost of this choice: a second account for the instructor (card, $1 hold).
2. Bedrock in depth, Azure and Google only cited. One account fewer; the filter part loses its measured default.
3. Azure in depth, as an instructor demo. Best for filters and closed OpenAI models; students need a card.
4. Google in depth. The instructor has the account, but the credit does not cover it, and paying means "Upgrade", which
   ends the trial's protection.

*Flips it:* the access test (build step 1) returns a quota of 0 and support does not fix it within a week: then option 3.

**Q102 - Hands-on or demo?**
1. *(recommended)* **Instructor runs it live; students repeat it at home on their own Free plan** (sign-up steps sent a
   week before). One account with quota 0 does not stop the class.
2. Hands-on in class, everyone on their own account.
3. Demo only.

*Flips it:* 3 volunteers sign up from Armenia and all 3 get a reply from the model: then option 2 is safe.

**Q103 - Who pays, with what cap?**
1. *(recommended)* **Nobody: a new AWS Free plan account and a free Azure account for the instructor, students on their
   own Free plan.** Neither can charge a card unless upgraded. Our script stops at $2 of credit and $0.75 on OpenRouter.
   Works only if the instructor never had an AWS account.
2. A paid AWS account with a $20 monthly spend limit (the smallest allowed).
3. Upgrade the Google trial and set a small spend cap. Real money on the card, and the trial protection ends.

*Flips it:* the instructor already had an AWS account: then option 2, or a colleague's new account.

**Q104 - Deck?**
1. *(recommended)* **A short deck (about 30 frames) and a notebook.** Roles, regions, quotas and stops are comparisons
   and pictures, not code.
2. Notebook only, with the tables as text.
3. Deck only, if no account works.

*Flips it:* no time before class: then 2, with the comparison tables as a handout.

**Q105 - Which earlier app moves?**
1. *(recommended)* **The agent loop of video 05**, rewritten with direct calls (its recorder stays behind, #116), with its known-answer
   questions run on both doors.
2. The Kargin agent (video 07): it has a real benchmark, but its default model on Bedrock is served only from US regions and
   needs a payment method, and how well `gpt-oss` reads Armenian is unknown.
3. The RAG app: fits best with "documents", but its practical (video 12) is not built, and `rag_demo.py` calls no model.

*Flips it:* video 12 is built first: then 3.

**Q106 - Where does video 16 deploy?**
1. *(recommended)* **Render for the students' path, AWS Lambda shown once by the instructor.** Render has free web
   services and describes workspaces with no payment method; it sleeps after 15 idle minutes and takes about a minute
   to wake [D1]. A project demo there does not vanish when a 6-month AWS plan ends. Lambda shows the point of this session:
   the app has a role and no key in it.
2. AWS Lambda (container image and function URL) for everyone. One platform for both sessions; more setup, and the
   Free plan ends after 6 months.
3. Google Cloud Run on the instructor's trial: the credit covers it, but everything stops on 19 Feb 2027, and it is
   instructor-only.

*Flips it:* every student gets a working AWS account: then 2.

Two common answers no longer work: a Docker or Gradio Space on Hugging Face now needs a paid plan to create (static
ones are free) [D2], and AWS App Runner is closed to new customers [D3].

## Risks

1. **Bedrock quota 0 on a new account.** The first request fails with "Too many tokens per day". Test before building;
   allow a week for AWS Support. Sources are forum posts, so I cannot say how common it is.
2. **"Most new customers" is not all.** AWS may ask a student for a card, and anyone who ever had an AWS account
   gets no Free plan. Hence demo first, hands-on at home.
3. **Surprise bills.** On AWS Free and Azure free accounts the only way to be charged is to upgrade. The notebook and
   the sign-up sheet say it in one line: never press "Upgrade" (AWS), "Remove spending limit" (Azure), "Activate" (Google).
   A budget alert is not a stop.
4. **The Google trial.** No call to the AI platform from that project: the credit does not cover it, and what happens
   to such a call on an unupgraded trial is not documented on the pages I read.
5. **Prices and names move.** Gemini 3.8 Flash doubles on 1 Jan 2027 (0.75 to 1.50 input) [G12]. Google's platform is on its
   third name [G1]. `gpt-oss-120b` on Bedrock is "active", but its guaranteed date ("not before 5 Aug 2026")
   has passed, so AWS could announce retirement with 6 months' notice [A7]. Re-read prices the week of the class.
6. **The guardrail in Armenian may not run on a new-style AWS account.** The Standard tier needs cross-region
   inference [A18], and the new sign-up says cross-region features are not supported [A3]. Test it early. Fallback: the
   Classic tier, which shows a filter that does not speak Armenian, plus the Azure run.
7. **Bedrock has two endpoints, and neither may do everything.** Guardrails work only on `bedrock-runtime` [A5]. For `gpt-oss-120b`
   the model page lists tool calling under `bedrock-mantle` and does not mention it for `bedrock-runtime` [A7], while the
   general endpoint page says both have it [A5]. The agent may have to use one endpoint and the filter test the other
   (different base URL and model name). One tool call in the access test settles it.
8. **The filter test set touches hard topics** (history of 1915, medicine, self-harm help lines). Only harmless
   questions, no attempts to get harmful text, and the instructor reads the list before the first run.
9. **Dependencies.** `boto3`, `aws-bedrock-token-generator` and `azure-identity` would join `ma`. Video 13 showed that uv can
   resolve oddly (#134), so this is a separate step with a check that nothing else moves.
10. **Private data.** AWS says Free plan accounts are not for sensitive data. Only public course data goes in.

## Build order

1. **Access test (blocks everything measured).** The instructor opens the accounts; the first call is one short
   prompt to `gpt-oss-20b` in Stockholm; read the applied quota; try one tool call on each endpoint and one guardrail in
   Armenian. The result decides Q101 and Q102.
2. **No account needed, can start now:** the price script over public price lists, the comparison frames, the agent
   rewritten so that the backend is one argument (tested on OpenRouter, about $0.05), the filter questions for review.
3. Dependencies into `ma`, pinned.
4. Notebook parts B to G, results to `results/*.json`.
5. Figures and deck from those files. 6. Sign-up sheet for students, a week before class. 7. Delete the keys, roles and
   guardrail; keep the results.

Time: writing the notebook, scripts and deck is about 100,000 tokens, so 12 to 15 minutes of my output; runs, compiling
and checking pages come on top and I have no measurement for them. The calendar is set by step 1: minutes if the
quota is there, days if it goes to support.

## Estimated spend

Prices from the table above. Output counts are guesses: `gpt-oss` thinks before it answers, so I took 10 times the
output of the saved video 05 run (62 calls, 30,814 tokens in, 1,867 out).

| Part | Arithmetic | Cost |
|---|---|---|
| Agent, two doors | 3 x that run per door: 93,000 in x 0.15 + 60,000 out x 0.60, per million = $0.050; x 2 | $0.100 |
| Filters, 40 questions | Bedrock with and without guardrail: 12,000 x 0.15 + 20,000 x 0.60 = $0.014; guardrail 120 units x 0.15 / 1,000 = $0.018; Azure `gpt-4.1-mini`: 6,000 x 0.40 + 10,000 x 1.60 = $0.018 | $0.050 |
| Latency, 3 regions x 10 calls | 1,500 x 0.15 + 6,000 x 0.60 | $0.004 |
| Access and quota checks | about 20 tiny calls | $0.005 |
| **One full run** | | **about $0.16** |
| **Ten runs while building** | | **about $1.60** |

Real money: only the OpenRouter half of the agent, about $0.50 for ten runs ($0.53 with the 5.5% fee). The rest is
free credit. Lambda and logs at this size should stay in the free tier.

## Not verified

- Whether a new AWS account opened from Armenia in December 2026 is asked for a card, and whether its Bedrock quota is above 0.
- Whether Guardrails' Standard tier (the one with Armenian) works on a new-style account.
- What a trial Google project gets back when it calls the AI platform.
- Whether Google Cloud billing accepts an Armenian billing address, and whether Express mode takes sign-ups from Armenia.
- Whether Armenian universities pass Microsoft's student check.
- When the AWS credit expires: the FAQ says both 6 and 12 months, the terms say 12. The Free plan ends at 6 either way.
- Whether Render asks for a card at sign-up; its docs only describe workspaces without one.
- Real speed, block rates and answer quality anywhere: nothing was called.

## Sources (all read 2026-12-22)

**AWS**

- [A1] https://aws.amazon.com/free/free-tier-faqs/
- [A2] https://aws.amazon.com/blogs/aws/aws-reimagines-the-getting-started-experience/
- [A3] https://docs.aws.amazon.com/accounts/latest/reference/supported-services-sign-up-new.html
- [A4] https://docs.aws.amazon.com/accounts/latest/reference/project-regions.html
- [A5] https://docs.aws.amazon.com/bedrock/latest/userguide/endpoints.html and https://docs.aws.amazon.com/bedrock/latest/userguide/inference-chat-completions.html
- [A6] https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys.html
- [A7] https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-oss-120b.html
- [A8] https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans-activities.html
- [A9] https://aws.amazon.com/education/awseducate/
- [A10] https://docs.aws.amazon.com/general/latest/gr/bedrock.html
- [A11] https://docs.aws.amazon.com/bedrock/latest/userguide/quotas.html
- [A12] https://docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html
- [A13] https://docs.aws.amazon.com/bedrock/latest/userguide/abuse-detection.html
- [A14] https://aws.amazon.com/bedrock/pricing/ and https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails.html
- [A15] (forum) https://repost.aws/questions/QUlIcRc5qET8eAtzSAXxmtwg
- [A16] (forum, moderator's reply) https://repost.aws/questions/QUGNVeydg-QEOwFvLM9v8GVQ
- [A17] (community post, 23 Oct 2026) https://builder.aws.com/content/3L6LZ9w7VY1uZqOxVrWGEAxOcyQ/new-aws-sign-up-experience-no-credit-card-required
- [A18] https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails-supported-languages.html and https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails-tiers.html
- [A19] https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/eu-north-1/index.json
- [A20] https://docs.aws.amazon.com/bedrock/latest/userguide/inference-prereq.html
- [A21] https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html
- [A22] https://docs.aws.amazon.com/accounts/latest/reference/create-spend-limit.html
- [A23] https://docs.aws.amazon.com/accounts/latest/reference/close-account-new-experience.html
- [A24] https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html

**Microsoft**

- [M1] https://learn.microsoft.com/en-us/azure/foundry/what-is-foundry
- [M2] https://learn.microsoft.com/en-us/azure/foundry/openai/api-version-lifecycle
- [M3] https://azure.microsoft.com/en-us/pricing/purchase-options/azure-account
- [M4] https://azure.microsoft.com/en-us/pricing/offers/ms-azr-0044p
- [M5] https://azure.microsoft.com/en-us/pricing/offers/ms-azr-0170p
- [M6] https://learn.microsoft.com/en-us/azure/foundry/openai/quotas-limits
- [M7] https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/deployment-types
- [M8] https://learn.microsoft.com/en-us/azure/foundry/responsible-ai/openai/data-privacy
- [M9] https://learn.microsoft.com/en-us/azure/foundry/guardrails/default-safety-policies
- [M10] https://learn.microsoft.com/en-us/azure/foundry/guardrails/how-to-create-guardrails
- [M11] https://prices.azure.com/api/retail/prices (region swedencentral)
- [M12] https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/configure-entra-id
- [M13] https://learn.microsoft.com/en-us/azure/cost-management-billing/costs/tutorial-acm-create-budgets
- [M14] https://learn.microsoft.com/en-us/azure/cost-management-billing/manage/spending-limit
- [M15] https://learn.microsoft.com/en-us/azure/foundry/concepts/cost-controls
- [M16] https://learn.microsoft.com/en-us/azure/azure-resource-manager/management/delete-resource-group

**Google**

- [G1] https://docs.cloud.google.com/free/docs/free-cloud-features
- [G2] https://docs.cloud.google.com/gemini/platform/models/start/openai
- [G3] https://docs.cloud.google.com/gemini/platform/models/maas/call-open-model-apis
- [G4] https://cloud.google.com/edu/students
- [G5] https://docs.cloud.google.com/gemini/platform/models/start/express-mode and https://cloud.google.com/terms/google-cloud-express
- [G6] https://aistudio.google.com/docs/available-regions and https://aistudio.google.com/docs/openai
- [G7] https://aistudio.google.com/docs/terms
- [G8] https://docs.cloud.google.com/gemini/platform/models/consumption-options/paygo/standard
- [G9] https://docs.cloud.google.com/gemini/platform/resources/data-residency
- [G10] https://docs.cloud.google.com/gemini/platform/resources/zero-data-retention
- [G11] https://docs.cloud.google.com/gemini/platform/models/capabilities/configure-safety-filters
- [G12] https://cloud.google.com/model-garden/partner-models/pricing and https://cloud.google.com/model-garden/pricing
- [G13] https://docs.cloud.google.com/gemini/platform/models/start
- [G14] https://docs.cloud.google.com/billing/docs/how-to/budgets
- [G15] https://docs.cloud.google.com/billing/docs/how-to/budgets-spend-caps
- [G16] https://cloud.google.com/blog/topics/cost-management/google-cloud-spend-caps-now-generally-available
- [G17] https://docs.cloud.google.com/resource-manager/docs/creating-managing-projects

**OpenRouter**

- [O1] https://openrouter.ai/api/v1/models and https://openrouter.ai/api/v1/models/openai/gpt-oss-120b/endpoints
- [O2] https://openrouter.ai/docs/guides/privacy/provider-logging
- [O3] https://openrouter.ai/docs/faq
- [O4] https://huggingface.co/openai/gpt-oss-120b (model card)

**Deploy**

- [D1] https://render.com/docs/free
- [D2] https://huggingface.co/docs/hub/spaces-overview
- [D3] https://docs.aws.amazon.com/apprunner/latest/dg/what-is-apprunner.html
