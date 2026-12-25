# Azure setup for video 14, click by click

For Aik. Written 2026-12-22 from Microsoft's own pages (linked at each step); no step has been tried on a real account
yet, so a button may have another name. **Do step 4 on the first day: it decides whether the rest makes sense.**

**[MONEY]** marks every moment where the card could be charged. There are three.

## When

Open the account **about 3 weeks before the class** (day 0), not earlier: the $200 credit lives 30 days and there is
one free account per person. That leaves a week for a quota problem, a week to build, and 9 spare days. If the class has
no date yet, wait.

If the class slips past day 30: **do not upgrade just for that.** The notebook keeps its saved outputs, and you are the only one
running it. Show the saved run, and run the OpenRouter doors live.

## The steps

**1. Open the free account.** https://azure.microsoft.com/en-us/pricing/purchase-options/azure-account
- Choose the **free account** ("Azure free account", $200 for 30 days). Not "Azure for Students": its terms say it is not
  for "professional trainings from for-profit organizations" ([offer terms](https://azure.microsoft.com/en-us/pricing/offers/ms-azr-0170p)).
- You need a phone number, a Microsoft or GitHub login, and a credit or debit card (no prepaid card).
- **[MONEY 1]** A hold of about $1 to check the card. It is released, not charged ([FAQ](https://azure.microsoft.com/en-us/pricing/purchase-options/azure-account), questions 11-12).
- Write down the date, and the date 30 days later.

**2. Check that the spending limit is on.** https://learn.microsoft.com/en-us/azure/cost-management-billing/manage/spending-limit
- https://portal.azure.com > search "Subscriptions" > your subscription > Overview.
- It is on by default on a free account. While it is on, services stop when the credit is gone.
- **[MONEY 2] Never press "Upgrade" or "Remove spending limit".** Either one ends the protection: after that the card pays.
  Decide it only on purpose, see step 4.

**3. Create the project, the resource and the resource group in one go.** https://learn.microsoft.com/en-us/azure/foundry/tutorials/quickstart-create-foundry-resources
- https://ai.azure.com > sign in > switch "New Foundry" on.
- "Create a new project". Name: `video14`. Open **Advanced options**: new resource group `rg-video14`, location **Sweden
  Central** (in the EU).
- Everything of this class goes into `rg-video14` and nothing else does. That makes step 12 one click.

**4. GATE: read your real quota, before anything else.** https://learn.microsoft.com/en-us/azure/foundry/openai/quotas-limits
- In the project: **Manage > Quota**. Note the "tokens per minute" of these models: `gpt-oss-120b`, `gpt-6-luna`, `gpt-5-mini`,
  `gpt-4.1-mini`. A screenshot is enough.
- Then try to deploy `gpt-oss-120b` (step 5). It costs nothing until you send text.

| What you see | What to do |
|---|---|
| `gpt-oss-120b` deploys | the plan works as written, go on |
| it does not, but another chat model does | tell Claude which one; the notebook only needs its name and price |
| every chat model shows 0 or "insufficient quota" | **stop.** This is likely (see the box). Choose: (a) upgrade to pay-as-you-go and use `gpt-6-luna`; (b) go back to Amazon Bedrock on its free plan; (c) keep Azure as cited slides, live demo on OpenRouter only |

> **Why this may fail.** Microsoft's table for free subscriptions ("Tier 0") lists three chat models. As of 22 Dec 2026:
> `gpt-4.1-mini` is *Deprecated*, and new customers cannot deploy a deprecated model; `o4-mini` was retired on 19 Nov 2026;
> `gpt-5-mini` has quota 0. Free subscriptions cannot ask for more. `gpt-oss-120b` is not in the table for any tier, so nobody
> but your own account can say. Users with the $200 credit reported zero quota: every GPT model in May, "several models" in Oct 2026.
> Sources: [quotas](https://learn.microsoft.com/en-us/azure/foundry/openai/quotas-limits),
> [retirement schedule](https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-retirement-schedule),
> [what "Deprecated" means](https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-retirements),
> [user, May](https://learn.microsoft.com/en-us/answers/questions/5906196/deploy-any-model-catalog),
> [user and Microsoft's reply, Oct](https://learn.microsoft.com/en-us/answers/questions/6039277/does-upgrading-azure-free-trial-to-pay-as-you-go-u).

**What an upgrade gives, on paper:** the same quota page lists, for the first pay-as-you-go tier ("Tier 1", global deployments),
`gpt-5-mini` with 1,000,000 tokens a minute, `gpt-6-luna` with 250,000 and `gpt-5.4-mini` with 1,000,000 (checked 22 Dec 2026).
Microsoft's staff say in the forum reply above that an upgrade does not promise a quota, so read the number again after it.

If you choose (a), **[MONEY 3]**: after "Upgrade" there is no spending limit. The rest of the credit still pays until day 30. The whole
demo costs about 5 cents a run, and the deployment's own speed limit caps an accident: 10,000 tokens a minute is at most 14.4
million tokens a day, $7.20 at `gpt-6-luna`'s output price. Upgrading does not guarantee a quota either; Microsoft's reply of
23 Oct says so.

**5. Deploy the model.** https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/deploy-foundry-models
- **Build > Catalog > Model Catalog** > the model > **Deploy > Custom settings**.
- Deployment name: `agent-global`. Type: **Global Standard** (paid per token; an idle deployment costs nothing). Never "Provisioned": that is
  billed by the hour. Tokens per minute: **10,000**.
- If the type **Data Zone Standard** is offered: a second deployment, `agent-eu`. If not, skip it; one slide stays cited.
- Leave the guardrail on **Default**. That is what we want to measure.

**6. Say hello** in the playground that opens. If it answers, the hard part is over.

**7. The address and the key.** Same page as step 5: **Build > Models** > the deployment > endpoint and key.
- Put them into the repository's `.env` yourself (it is ignored by git). Do not paste the key into a chat.
```
AZURE_BASE_URL=https://YOUR-RESOURCE.openai.azure.com/openai/v1/
AZURE_API_KEY=...
AZURE_DEPLOYMENT=agent-global
AZURE_DEPLOYMENTS=agent-global,agent-eu
```

**8. The role (for the "no key" part).** https://learn.microsoft.com/en-us/azure/foundry/concepts/rbac-foundry
- https://portal.azure.com > `rg-video14` > the Foundry resource > **Access control (IAM) > Role assignments**.
- "Foundry User" (old name: "Azure AI User") should already be there with your name: the portal adds it for you. If not: **Add role assignment > Foundry User > yourself**.
- For the demo cell "remove the role": delete that one assignment here, wait 5 minutes, run the cell, add it back. You stay
  Owner; Microsoft's table shows that Owner alone may not call models.
- The notebook opens the browser once to log in. No command line needed.

**9. An alarm and a stop.**
- Alarm: portal > **Cost Management > Budgets > Add**: $5 a month, e-mail at 50% and 100%. It only sends mail: "your
  consumption isn't stopped" ([page](https://learn.microsoft.com/en-us/azure/cost-management-billing/costs/tutorial-acm-create-budgets)).
- Stop: Foundry > **Manage > Cost > Cost Control > Create**: the resource, Spending, $5, monthly, "Block usage" at 100%
  ([page](https://learn.microsoft.com/en-us/azure/foundry/how-to/create-cost-controls)). It is a preview and covers GPT and o-series
  models; the list there shows whether your deployment counts. On the free account the spending limit of step 2 is the real stop.

**10. Tell Claude "the account is ready".** Then `build_cloud_nb.py --azure` runs the Azure cells (about 10 minutes, about 5 cents of
credit), and the red TBD marks on the slides get their numbers. First read `data/v14_filter_questions.md` and say OK or what to change.

**11. The lecture.** Before class: does the deployment still answer (step 6)? Is it before day 30?

**12. Delete everything, the same evening.** https://learn.microsoft.com/en-us/azure/azure-resource-manager/management/delete-resource-group
- Foundry > Build > Models: delete the deployments. Then portal > **Resource groups > `rg-video14` > Delete resource group**, type its name.
- Run the last notebook cell: it must say "closed". Delete the four `AZURE_` lines from `.env`.
- The name of the resource stays reserved for 48 hours ([page](https://learn.microsoft.com/en-us/azure/ai-services/recover-purge-resources)). That is normal.
- Done with Azure for good? Portal > Subscriptions > **Cancel subscription**
  ([page](https://learn.microsoft.com/en-us/azure/cost-management-billing/manage/cancel-azure-subscription)). Billing stops at once; the subscription is deleted after 90 days.
- Do nothing at all, and the free account switches itself off on day 30.
