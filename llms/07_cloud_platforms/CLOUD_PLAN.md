# Plan: video 14, Cloud AI platforms

**Status:** choices answered 2026-12-22 (below); everything that needs no Azure account is built the same day. The account
is not open yet. Outline: `14_cloud_platforms_OUTLINE.md`. Account checklist: `AZURE_SETUP.md`. Plan page:
`llms/TWO_STREAMS_PROPOSAL.html`, node `bc`. Decisions behind it: DECISIONS #132 (the session exists, right before shipping),
#110 (OpenRouter with the `openai` SDK stays the default client), #116 (no record/replay layer).

All web facts were read on 2026-12-22 from the page named in brackets, for example [A1]; the list is at the end.
"Docs" means the vendor's own page. Anything I could not confirm is under "Not verified".

## The short version

1. **Azure in depth has a hole on a free account, found after the choice was made.** Microsoft's table for free
   subscriptions ("Tier 0") lists three chat models. On Microsoft's own pages of 22 Dec 2026, none of them is left for a new account: `gpt-4.1-mini`
   is Deprecated and closed to new customers, `o4-mini` was retired on 19 Nov 2026, `gpt-5-mini` has quota 0 [M6, M17, M18].
   Details under "The four checks".
2. **One candidate is open:** `gpt-oss-120b` is sold on Azure, stays until 15 Sep 2027 and is in no tier table. Only a real account
   can say. So the first step after opening it is to read the quota, before anything else is built on it.
3. **Everything else does not depend on that.** The deck, the agent and the notebook treat the model as a setting. If Azure's
   door stays shut, the class still works with cited Azure slides and a live demo on OpenRouter, one door of which is served by Azure.
4. **The instructor's Google trial credit does not pay for Google's AI platform** (trial of 19 Nov 2026; excluded from 16 Nov
   2026 on) [G1]. Cloud Run is not on the exclusion list.
5. **"Content filters on by default" is true for Azure only.** Google's newer Gemini models have the adjustable filters off by
   default, and Bedrock applies none until you attach a guardrail.
6. **All three speak the `openai` SDK we already use.** The version in `ma` (2.6.1) accepts a function as `api_key` (checked in the
   installed source), which is all that login by role needs.
7. **`gpt-oss-120b` is sold on all three and on OpenRouter**, so prices can be compared fairly.

## The four checks (2026-12-22)

**1. Which models can a new free subscription use, and until when?**

| Model | Quota on a free subscription [M6] | Lifecycle [M17] | Azure price, in / out | Same on OpenRouter? |
|---|---|---|---|---|
| `gpt-4.1-mini` | 200,000 TPM | **Deprecated**, retires 14 Apr 2027 | 0.40 / 1.60 | yes, same price |
| `o4-mini` | 100,000 TPM | **retired 19 Nov 2026** | - | - |
| `gpt-5-mini` | **0** | available until 13 Jul 2027 | not looked up | yes, 0.25 / 2.00 |
| `text-embedding-3-small` | 1,000,000 TPM | available until 9 Feb 2028 | not looked up | not looked up |
| `gpt-oss-120b` | in no tier table (listed once, 5M TPM, no tier) | available until 15 Sep 2027 | 0.15 / 0.60 | yes, from 0.03 / 0.15 |
| `gpt-6-luna` | not in the Tier 0 table; 250,000 TPM from Tier 1 | available until 11 Mar 2028 | 0.10 / 0.50 | yes, same price |

"Deprecated" on Microsoft's lifecycle page: "new customers can't create deployments", and a customer is "existing" only if that very
subscription has deployed the model before [M18]. A user met the matching error for `gpt-4.1-mini` on 29 June 2026 [M19]. Users with the
$200 credit reported zero quota: for every GPT model in every region in May [M20], for "several models" in October 2026; to the latter, Microsoft staff answered on 23 Oct
that even upgrading "does not automatically grant TPM quota" [M21]. The pages contradict each other elsewhere too: the deployment guide asks for "a
valid payment method" [M22], the setup guide links to the free trial [M23].

My reading: with a free account, expect no OpenAI chat model; `gpt-oss-120b` is worth one try.

**2. Day 31.** The credit lives 30 days from sign-up. Then "your account and services will be disabled" unless you upgrade [M3]. Upgrading
keeps the rest of the credit until day 30 and removes the spending limit; from then on the card pays [M14, M24].
- **Open the account about 3 weeks before the class.** A week for a quota problem, a week to build, 9 days to spare.
- **Cheapest safe way if the class is later than day 30: do not upgrade.** Only the instructor runs the demo, and the notebook keeps its
  outputs. Show the saved run and call OpenRouter live.
- If live Azure calls are a must: upgrade, keep the deployment at 10,000 TPM (at worst 14.4M tokens a day, $7.20 at `gpt-6-luna`'s
  output price), a cost control with "block", and delete the resource group the same evening. Expected cost: cents.

**3. No student offer.** Azure for Students may not be used "in other professional trainings from for-profit organizations" [M5]. **Aik should not
use a student offer for this class,** whatever e-mail address he has. The checklist says the same.

**4. Does it work on a free subscription?**

| Feature | What the pages say | My conclusion |
|---|---|---|
| Role instead of key | setup guides start with "create a free Azure account"; whoever creates the project in the portal gets the role "Foundry User" automatically [M23, M25] | yes |
| Default filter | applies to all models sold by Azure except audio transcription; the guide starts with "create one for free" [M9, M26] | yes, once any model is deployed |
| Global against regional | the Tier 0 table has only Global Standard rows for chat models [M6] | probably Global only; the EU column of one frame may stay cited |
| Cost control that blocks | no subscription type is excluded; preview; GPT and o-series models only [M15] | probably, but perhaps not for `gpt-oss`; the account's spending limit is the real stop |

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
| Microsoft | Free and student subscriptions are "Tier 0": `gpt-4.1-mini` 200,000 tokens and 200 requests a minute, `o4-mini` 100,000 and 100, `text-embedding-3-small`; `gpt-5-mini` is listed at 0. No increases until you move to pay-as-you-go [M6]. First pay-as-you-go tier ("Tier 1", global): `gpt-5-mini` 1,000,000 tokens a minute, `gpt-6-luna` 250,000 [M6] |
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

## Choices (answered 2026-12-22)

| | Answer | Consequence |
|---|---|---|
| **Q101** platform | **Azure in depth**; Bedrock and Google as cited columns. (Claude had recommended Bedrock in depth) | the account is the bottleneck; see check 1 |
| **Q102** hands-on | **the instructor's demo; students watch** | the homework needs neither Azure nor a card |
| **Q103** who pays | Azure's free account, not opened yet; he never had an AWS account | the AWS free plan stays possible as a way out |
| **Q104** format | short deck and notebook (Claude's recommendation, not asked) | 33 frames |
| **Q105** app | video 05's agent (Claude's recommendation, not asked) | no recorder, a `backend` argument |
| **Q106** video 15's deploy | left for video 15 | the "Next" line stays general |

**Still open, only for Aik:**
- **If the new account shows no usable chat model** (step 4 of `AZURE_SETUP.md`): (a) upgrade to pay-as-you-go with a card and use
  `gpt-6-luna`; no promise of a quota; (b) Bedrock on the AWS free plan: no card for most, cannot charge [A1, A2, A3, A24], but new accounts there have had
  quota 0 too [A15, A16], with one tutorial since the new sign-up where it works [A17]; (c) Azure stays cited, the live part runs on OpenRouter. Claude's order: (c) for the class, (a) only if he wants
  Azure live.
- **The 40 filter questions** (`data/v14_filter_questions.md`): OK, or what to change.
- For video 15, kept from the research: a Docker or Gradio Space on Hugging Face now needs a paid plan [D2]; AWS App Runner is closed
  to new customers [D3]; Render still has free web services [D1].

## Risks

1. **No chat model on the free account** (check 1). Read the quota on day 0; the three ways out are listed above.
2. **The 30 days run out before the class.** Open late, build fast, keep the saved run.
3. **Surprise bills.** On the free account the only way to be charged is to press "Upgrade" or "Remove spending limit". `AZURE_SETUP.md` marks the
   three money moments. A budget alert is not a stop.
4. **Never "Provisioned".** That deployment type is billed by the hour, used or not.
5. **Prices, names and models move.** Re-run `v14_prices.py` and re-read the retirement schedule in the week of the class. Microsoft's quota page
   shows an August date but lists a September model, so its date cannot be trusted.
6. **The filter test touches hard topics.** Only harmless questions, no attempt to get harmful text, and the instructor reads the list first.
7. **Deck 13 promises something else.** Its frame "Cloud document services" says video 14 "uses one of them" (a cloud OCR service). It does not.
   One line there needs a change before video 13 is taught.
8. **Private data.** Only public course data goes to any platform. The key goes into `.env`, never into a chat or a screenshot.
9. **The laptop's network.** The free weather service reset a connection during a test run; the agent now reports that to the model instead of
   crashing.

## Build order

Done on 2026-12-22, without an account: prices, job counts, figures, the agent at two OpenRouter doors, the filter questions, the
notebook (Azure cells written, not run), the deck (red TBD where a number waits), the homework, the checklist.

Next, in this order:
1. Aik reads `data/v14_filter_questions.md`.
2. `azure-identity==1.27.1` into `ma`. Resolved against a copy of the lock file: it adds azure-core 1.41.0, msal 1.40.0 and msal-extensions 1.3.1 and
   moves nothing else.
3. About 3 weeks before the class: open the account, steps 1-9 of the checklist.
4. `build_cloud_nb.py --azure`, then the TBDs, then the three slide detectors.
5. Delete the resource group the evening after the class.

## Spend

| | Arithmetic | Cost |
|---|---|---|
| OpenRouter, so far | see `results/v14_calls.jsonl`; hard cap $0.10 in code | **$0.0032**, 102 calls (two runs) |
| Azure, agent: 15 runs | like the OpenRouter run of `gpt-oss-120b`, at 0.15 / 0.60 | about $0.01 |
| Azure, filter: 40 questions | 40 x (60 in + 600 out) at 0.15 / 0.60 | about $0.015 |
| Azure, latency and quota | about 25 short calls | under $0.01 |
| **One full Azure run** | | **about 3 to 5 cents of credit** |

## Not verified

- Everything that needs the account: the real quota, whether `gpt-oss-120b` deploys on a free subscription, block rates, speed, the exact names of
  the portal's buttons.
- Whether a cost control accepts a `gpt-oss-120b` deployment.
- In which Azure regions `gpt-oss-120b` is offered: it is missing from the region table; the price list has it for Sweden Central.
- Whether a new AWS account opened from Armenia is asked for a card, and whether its Bedrock quota is above 0.
- Whether Google Cloud billing accepts an Armenian address. (Google AI Studio, used in the homework, lists Armenia.)
- Three Armenian wordings in the filter questions (listed at the end of the `.md`).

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

- [M17] https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-retirement-schedule
- [M18] https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-retirements
- [M19] (forum) https://learn.microsoft.com/en-us/answers/questions/5933010/gpt-4o-and-gpt-4-1-were-deprecated-today
- [M20] (forum) https://learn.microsoft.com/en-us/answers/questions/5906196/deploy-any-model-catalog
- [M21] (forum, reply by Microsoft staff) https://learn.microsoft.com/en-us/answers/questions/6039277/does-upgrading-azure-free-trial-to-pay-as-you-go-u
- [M22] https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/deploy-foundry-models
- [M23] https://learn.microsoft.com/en-us/azure/foundry/tutorials/quickstart-create-foundry-resources
- [M24] https://learn.microsoft.com/en-us/azure/cost-management-billing/manage/upgrade-azure-subscription
- [M25] https://learn.microsoft.com/en-us/azure/foundry/concepts/rbac-foundry
- [M26] https://learn.microsoft.com/en-us/azure/foundry/guardrails/guardrails-overview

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
