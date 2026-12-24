---
title: "Medicine for ML people"
kicker: "LESSON 1"
minutes: 90
summary: "How a patient moves through a hospital, who decides what, where the data come from and what a label really is, and how an idea becomes an approved product."
fast: "Read sections 1, 2 and 4, then the cheat sheet (30 min). Section 4 explains why medical labels are not what they seem."
---

## The nurse, the lamp and the slow internet {#case}

::: {.story title="an eye test in eleven clinics"}
Diabetes can destroy the retina, the light-sensitive layer at the back of the eye. If it is seen early, the damage can often be stopped. A Google team had trained a network that finds this disease on photos of the retina with more than 90% sensitivity and specificity. In Thailand, a patient could wait up to 10 weeks for an eye doctor to look at the photo. The network answers in seconds.

The team visited eleven clinics and then watched the system at work in three of them [@beede2020]. In the first six months, 1,838 photos were uploaded. The system refused 393 of them (21%), because they were not sharp or not bright enough. Only two of the eleven clinics had a room that could be made dark. In one clinic the internet failed for two hours, and 100 patients were screened that day instead of 200. Some nurses even advised patients against taking part, because a bad result, or just a bad photo, meant an immediate referral to a hospital far away.
:::

On the test set, nothing was wrong. The system failed where a model touches a hospital: how the picture is taken, who waits, who has to travel, who decides.

This lesson gives you the map of those places. After it, you should be able to talk with a doctor for half an hour and ask good questions.

| Question | Section |
|:-----------|:--:|
| What happens to a patient, and who decides at each step? | 2 |
| Which data does each step leave behind, and where are they stored? | 3 |
| What does a label in such data really say? | 4 |
| How do you work with clinicians, and what are you allowed to do with their data? | 5 |
| What stands between a paper and a product? | 6 |
| Which data can you get today, from your desk? | 7 |

## The path of one patient {#path}

Take an invented patient. Ms. K. is 64. She has coughed for eight weeks and has lost weight. Almost every step of her path is a possible job for a model.

| Step | What happens | Who decides | Data left behind | A model could |
|:----|:--------|:-----|:------|:-------|
| 1. Referral | Her family doctor (GP) orders a chest X-ray, sees a shadow, and sends her to a hospital | GP | letter, X-ray | flag the X-ray as urgent |
| 2. History | A doctor asks: since when, how bad, earlier diseases, drugs, smoking, family | hospital doctor | free text | write the summary |
| 3. Examination | Listening to the lungs, feeling the neck, blood pressure, oxygen | doctor, nurse | free text, vital signs | warn about bad trends |
| 4. Tests | Blood, then a CT of the chest, then a **biopsy**: a small piece of tissue is taken out | doctor orders; radiologist and pathologist read | lab values, images, reports, tissue slides | find and measure the lesion |
| 5. Differential diagnosis | A list of possible causes gets shorter with every result | doctor | often nothing: it happens in the head | suggest what is missing on the list |
| 6. Treatment | Several specialists meet and recommend a plan; the patient agrees or not | tumour board and patient | protocol, orders, consent form | predict who benefits |
| 7. Follow-up | A CT every few months: is it growing again? | cancer specialist | new images, new notes, outcome | compare today with last time |

Two words you will hear every day. A **symptom** is what the patient tells ("I am short of breath"). A **sign** or **finding** is what somebody else observes ("the lung sounds dull on the left").

The oldest tool is still strong. In a small British study from 1975, doctors wrote down their diagnosis after the referral letter and the talk with the patient. For 66 of 80 new patients it was already the one that was accepted two months later. The examination helped in seven patients, and the laboratory in another seven [@hampton1975]. Keep this in mind when a dataset has images and lab values, and no word of what the patient said.

### The differential: a probability table in the doctor's head

The **differential diagnosis** (short: "the differential") is the list of diseases that could explain the picture. Each new result moves the probabilities. You know this as Bayes' rule with more than two classes.

::: {.worked title="chest pain, and one blood test"}
A man of 58 comes to the emergency room with sudden chest pain. All numbers are invented. Before any test, the doctor thinks of four explanations. Then a blood test for heart damage comes back **raised**.

| Explanation | Before | Raised test in this disease | Product | After |
|:-----|:--:|:--:|:--:|:--:|
| Heart attack | 20% | 90% | [0.180]{.n1} | 80% |
| Lung embolism (a clot in the lung) | 5% | 40% | [0.020]{.n2} | 9% |
| Torn aorta (the main artery) | 1% | 25% | [0.0025]{.n3} | 1% |
| Harmless, for example a muscle | 74% | 3% | [0.022]{.n4} | 10% |

The sum is [0.180]{.n1} $+$ [0.020]{.n2} $+$ [0.0025]{.n3} $+$ [0.022]{.n4} $= 0.2245$. Divide each product by it: $0.180/0.2245 = 80\%$, and so on. Each colour is one disease.

One test moved every line, also the diseases it was not made for.
:::

A classifier would now output "heart attack, 80%" and stop. A doctor doesn't. A torn aorta is still possible at 1%, and there the usual treatment of a heart attack, drugs against clotting, is dangerous. This mistake really happens. In a Canadian hospital, 39% of 66 patients with this kind of aortic disease first got a wrong diagnosis, most often a heart attack or a related heart problem, and patients who had received drugs against clotting had more major bleeding (38% against 13%) [@hansen2007].

::: {.key}
A diagnosis is not an argmax. Doctors weigh probability **and** harm. They ask first: "what must I not miss?", and only then: "what is most likely?"
:::

### Who works there

| Person | What they do and decide |
|:----|:-----------|
| Family doctor (GP) | First contact. Decides who goes to a hospital. |
| Emergency doctor | Decides who is seen first, who stays, who goes home. |
| Ward doctor | Runs the daily care: orders tests, writes notes and the discharge letter. |
| Radiologist | Reads images and writes a report. Rarely meets the patient. |
| Pathologist | Looks at tissue under a microscope. In cancer, this is usually the final word. |
| Nurse | With the patient all day. Measures, gives drugs, often notices trouble first. |
| Radiographer | Runs the scanner and positions the patient. |
| Tumour board | Meeting of specialists that recommends a cancer treatment. |

In Germany you will also hear ranks: *Assistenzarzt* (in specialist training), *Facharzt* (specialist), *Oberarzt* (supervises), *Chefarzt* (leads the department). Ask which of them made your labels.

### Four questions that look the same to a classifier

"Predict disease from image" can mean four different jobs.

| Job | The question | Who is tested | How you learn the truth |
|:---|:------|:----|:------|
| Screening | Who of these healthy people needs a closer look? | People without symptoms, disease is rare | Further tests, or years of waiting |
| Diagnosis | This person is ill. What is it? | People with symptoms | Biopsy, expert panel, follow-up |
| Prognosis | We know the disease. What will happen? | Patients with the disease | Time, but the treatment changes the outcome |
| Treatment choice | Will drug A help this person more than drug B? | Patients before a decision | Never for one person: you see only one of the two outcomes |

::: {.warn}
**"Predictive" means something else here.** In medicine, a **prognostic** marker says how the patient will do, whatever the treatment. A **predictive** marker says who benefits from a certain treatment. To show it, you need patients with and without the treatment, best from a randomised trial [@ballman2015]. A model that predicts survival well is prognostic. Lesson 9 explains why the step from one to the other is so hard.
:::

Screening has its own traps, because the test itself changes the statistics.

::: {.worked title="survival goes up, nobody lives longer"}
This example is from Gerd Gigerenzer and colleagues [@gigerenzer2007].

**Trap 1, lead time.** A group of men gets the diagnosis at age 67, because of symptoms. All die at 70. Five-year survival: 0%. Now the same men are screened and get the diagnosis at 60. All still die at 70. They lived 10 years with the diagnosis, so five-year survival is 100%. No life got longer.

**Trap 2, overdiagnosis.** Of 1,000 men with a growing cancer, [440]{.n1} are alive after five years: 44%. Screening finds the same 1,000 and also [2000]{.n2} men with a cancer that would never have caused trouble. Now ([440]{.n1} $+$ [2000]{.n2}) $/\,3000 = 81\%$ survive. The number of deaths is 560 in both cases.

Red: survivors with a dangerous cancer. Blue: people who became patients for nothing.
:::

So for screening, count **deaths in the whole invited group**, not survival after diagnosis. A detector that finds more small lesions may be better, or may only produce more blue patients.

### Words you will meet in papers

| Word | In plain words |
|:----|:-----------|
| benign / malignant | harmless growth / cancer |
| lesion | any damaged or unusual spot; says nothing about the cause |
| grading / staging | how wild the cells look / how far the cancer has spread |
| comorbidity | another disease the patient has at the same time |
| indication / contraindication | a reason for a treatment / a reason against it |
| retrospective / prospective | uses data that already exist / plans first, then collects |
| baseline | the state at the start of the study, not a simple model |
| endpoint | the outcome that a study measures, fixed before it starts |
| standard of care | what a good hospital does today; the fair comparison |
| reference standard | the best available way to know the truth, for example a biopsy |
| adverse event | something bad that happens during a treatment, caused by it or not |

:::: {.check}
::: {.q}
A company says: "With our detector, five-year survival rose from 70% to 90%." What do you ask?

Did fewer people in the invited population die? Earlier diagnosis (lead time) and harmless extra cases (overdiagnosis) both raise survival without helping anyone.
:::

::: {.q}
Your model predicts from an MRI how long patients with a brain tumour will live. Is that screening, diagnosis, prognosis or treatment choice? What may you not conclude?

Prognosis. You may not conclude that patients with a bad prediction should get more, or less, treatment. For that you need to know how the treatment changes the outcome.
:::
::::

## The data, and where they live {#data}

A hospital has no single database. Each department has its own system, often from a different company. So the first question in a project is not "which architecture?" but "in which system is this, and who can export it?"

| Data | What it is | Where it lives | Usual format |
|:---|:-------|:----|:---|
| Images | X-ray, CT, MRI, ultrasound | **PACS**, the picture archive | DICOM |
| Structured record | diagnoses, procedures, drugs, admissions, vital signs | **EHR** (electronic health record), in German **KIS** | tables, codes |
| Notes | history, progress notes, reports, discharge letters | EHR, radiology system | free text |
| Lab values | blood, urine: number, unit, normal range, time | **LIS**, the laboratory system | tables, LOINC |
| Signals | ECG (heart), EEG (brain), curves in the ICU (intensive care unit) | the device, ICU system | many, often closed |
| Pathology | tissue slides, scanned at high magnification | pathology archive, still often glass in a drawer | very large image files |
| Genomics | DNA or RNA of the patient or the tumour | sequencing lab, often outside the EHR | text files of reads and variants |

### How big is all this?

::: {.demo #sizes title="from one number to one genome"}
:::

Size and importance have little to do with each other. A single lab value of 8 bytes can stop an operation. The size matters in another way: networks rarely read a whole CT or slide in full resolution at once. The pipeline cuts or shrinks first, and that step can lose the lesion.

### The standards you will meet

Two hospitals can both store "heart attack" and still not understand each other. Standards solve parts of this. Some describe the **container**, others the **meaning**.

| Standard | Kind | What it does |
|:---|:--|:--------|
| **DICOM** | container | Images plus a header: patient, scanner, settings, date [@dicom2026]. Lesson 3 opens one. |
| **HL7 FHIR** | container | Exchange of records over the web. Everything is a "resource": Patient, Observation, Medication [@fhir2026; @mandel2016]. |
| **ICD-10** | meaning | Codes for diagnoses. German hospitals must use the German version [@sgb2026]. |
| **SNOMED CT** | meaning | A very detailed medical vocabulary with relations between terms, more than 360,000 concepts [@snomed2026]. |
| **LOINC** | meaning | Codes for "what was measured", mainly laboratory tests [@bodenreider2018]. |

An example: "blood sugar 180 mg/dl at 7:30" becomes a FHIR *Observation* with a LOINC code for "glucose in blood", a value, a unit and a time. The diagnosis "type 2 diabetes" gets the ICD-10 code E11.

::: {.warn}
**An ICD code is a bill, not a diagnosis.** Hospitals use these codes to get paid. They are often assigned at the end of the stay and follow payment rules. A model that "predicts ICD codes" learns medicine and accounting at the same time.
:::

:::: {.check}
::: {.q}
A colleague sends you "the CT data" as PNG files. What has been lost?

The DICOM header: pixel size, slice distance, scanner, settings, date. Often also the grey-value range, since a PNG usually has 8 bits. You can't measure a tumour in millimetres any more, and you can't check for scanner effects.
:::

::: {.q}
Which systems do you need for the question "does this lung finding on CT predict death within one year"?

At least the PACS (images), the EHR (diagnoses, treatment, dates) and a source for deaths outside the hospital, such as a registry. The last one is often forgotten: patients who die at home look like survivors.
:::
::::

## Why the data are messy, and what a label really is {#labels}

### The record describes the hospital, not only the patient

In a clean dataset, measurements are taken by a plan. In a hospital, they are taken **because somebody was worried**. That is a signal in itself.

A Boston team tested this with 272 common laboratory tests and 669,452 patients. They asked which part of the data predicts survival over three years [@agniel2018]. For 233 of the 272 tests, the mere fact that the test was ordered was linked to survival, without any look at the result. And for 118 of 174 tests, the **time** of the order (hour, weekday, how often) predicted survival better than the value itself.

Think of a blood test at 3 o'clock in the night. Nobody does this for a healthy person. A network that sees the timestamp learns the worry of the doctor. It looks excellent in the test set, and repeats what the staff already knew.

::: {.key}
Missing values, timestamps and repeated tests in medical data are not noise. They carry the **decisions** of the staff. Always ask: does my model know something the doctor doesn't, or has it learned to read the doctor?
:::

More reasons for the mess, each with its result for you:

| What happens | What you see in the data |
|:-------|:--------|
| Units and devices change | A jump in a lab value in March 2019, for everybody |
| Patients go to another hospital | No follow-up; "no event" may only mean "not here" |
| Free text is short and local | "V.a. PE" in a German note means "suspected lung embolism", not "lung embolism" |
| A negative finding is not written down | "Not mentioned" is not the same as "not there" |

### Five kinds of labels

"Ground truth" is a dangerous phrase in medicine. Some person or process produced the label.

| Label comes from | What it really says | Typical gap |
|:-----|:-------|:--------|
| Tissue or later outcome | What was there, as well as we can know | Only patients who had a biopsy or came back |
| Panel of experts | What several experts agree on | Expensive, small, hard cases are often dropped |
| One expert | One opinion on one day | The next expert differs |
| Text of the report, read by a program | What the radiologist found worth writing | Known old findings are not mentioned again |
| Billing code | What was paid | See the warning above |

How much do experts differ? In a study with 115 US pathologists and 240 breast biopsies, 75.3% of the diagnoses agreed with the panel. For clear cancer it was 96% [@elmore2015]. Even the three panel members all agreed, before discussion, in only 75% of the cases. For many cases between healthy and cancer there is no hidden truth that a better network could find, only disagreement.

Reports make a second problem. A radiologist who labels the **report** and a radiologist who labels the **image** often don't agree with each other [@jain2021]. The report answers the question of the doctor who sent the patient. It is not a list of everything in the picture. When a radiologist checked about 700 images from two public datasets, the text-mined labels of ChestX-ray14 were clearly worse than its own paper said: the share of correct positive labels was mostly 10 to 30% lower [@oakdenrayner2020].

::: {.take}
Look at 100 cases by eye before you train anything, and show 20 of them to a clinician. In my view, no other hour in a project pays back so well.
:::

### When was it known?

The last trap is time. A model for the emergency room may use only what is known **at that minute**. But a database shows the whole stay at once. The final diagnosis code is stored under the admission, although it was written a week later.

So draw a line at the moment of the decision, and check for each variable on which side of the line it was **recorded**. Using something from the other side is called **label leakage**. It is the first thing a good reviewer looks for.

:::: {.check}
::: {.q}
Your model for sepsis uses "blood culture taken: yes/no" and reaches an AUC of 0.92. What is the problem?

A blood culture is taken when a doctor already suspects an infection. The model has learned the suspicion. It would ring after the doctor has thought of it, so the alarm is of little use.
:::

::: {.q}
A model reaches 85% agreement with the labels of one pathologist. Two pathologists agree with each other in 75% of the cases. Is the model better than a pathologist?

You can't say. It may have learned the habits of this one person. You need labels from several experts, or a harder truth such as the later course of the disease.
:::

::::

## Working with clinicians {#work}

### Does the model fit into the day?

Before you improve a metric, find out what it does to somebody's day. Take a popular product. An AI looks at every new scan and moves urgent ones to the top of the radiologist's list. This is called **triage** or worklist prioritisation. It only changes the order. How much does it help?

::: {.worked title="the urgent scan at the end of the list"}
Twelve scans are waiting, and one is being read, with 5 minutes left on average. Reading takes 10 minutes each. A scan with a bleeding in the brain arrives as number 13.

- **Without AI:** it waits for the current scan and 12 others, $5 + 12 \times 10 =$ [125]{.n1} minutes.
- **With AI, found:** it goes to the front and waits only until the current scan is finished, [5]{.n2} minutes. It saves $125 - 5 = 120$ minutes.
- **With AI, missed:** it stays at the end. While it waits, three more scans arrive and get a flag, right or wrong. They pass it. It waits $125 + 3 \times 10 =$ [155]{.n3} minutes.
- **At night, no list:** it waits 5 minutes with or without AI. The product is useless.

Red: before. Blue: found by the AI. Orange: missed by the AI.
:::

::: {.demo #worklist title="who waits when an AI sorts the list?"}
:::

The demo uses queueing theory, as researchers at the US regulator FDA did in detail. Their conclusion: such a tool helps most when the reading room is busy and short of staff [@thompson2024]. Two studies show the range. In a simulation with London data, the delay for critical chest X-rays fell from 11.2 to 2.7 **days** [@annarumma2019]: a very long list. In a US centre, head scans that the AI flagged for bleeding waited 12 minutes and the others 15 [@oneill2021]: a short list. There, a mere pop-up message had no effect at all. Only changing the order did.

And the missed cases? In a simulation of a German hospital, the average delay for a collapsed lung fell from 80 to 36 minutes, but the **longest** wait grew from 890 to 1,293 minutes. The authors suggest a simple repair: whoever has waited too long goes to the front [@baltruschat2021].

### Seven questions for the first meeting

| Ask | Because |
|:-------|:--------|
| Which decision will be different? | No decision, no use. |
| Who acts, and at what moment? | It tells you which data exist at that time. |
| What happens today, without a model? | This is your real baseline. |
| How often does this happen here? | It gives you prevalence and sample size. |
| Which error is worse, and by how much? | You need it for the threshold (Lesson 2). |
| How do you find out later who was right? | This is your label. |
| What would make you switch it off? | You learn what they fear. |

Clinicians have little time, and they talk in cases. Bring three printed cases, not a loss curve. Say "of 100 alarms, 12 are right" instead of "precision 0.12". And ask for ten patients first, not for "all the data".

### What you are allowed to do (Germany, end of 2026)

Four rules matter most for research in Germany. This is an overview, not legal advice.

| Rule | What it means for you |
|:----|:----------|
| **Ethics committee.** The professional codes of the state medical chambers, here Baden-Württemberg | Doctors who join a research project that touches a person's body or mind, or uses tissue or data that can be linked to a person, must get advice from an ethics committee **before** it starts [@berufsordnung2020]. Your medical partner hands in the application; you write the technical part. |
| **Health Data Use Act** (GDNG, 2024), section 6 | A hospital may use the data from its own treatment for research, in pseudonymised form. Giving personal data to others is forbidden unless the patient agrees or another law allows it; publicly funded networks can get an exception [@gdng2024]. |
| **Medical device law** (MPDG), section 47 | If your unapproved model is tested **on patients**, it is a clinical investigation. It needs at least a positive vote of the ethics committee and a report to the federal authority first [@mpdg2020]. |
| **European Health Data Space** | From March 2029, researchers can apply for health data from all of Europe through national offices. Genomic data follow in 2031 [@ehds2025]. |

**Pseudonymised** means that names are replaced by a code, and somebody holds the key. **Anonymised** means that nobody can find the person again. For a head CT, a rare disease or a genome, true anonymity is very hard. Lesson 11 shows why.

:::: {.check}
::: {.q}
A hospital has no waiting list for its CT scans. A company offers a triage AI with 95% sensitivity. What do you tell the head of radiology?

It will save almost no time, because there is nothing to overtake. Ask when the list is long: at night, at weekends, or in outpatient care, and measure the waiting time there first.
:::

::: {.q}
You want to test a model on old CT scans of a partner hospital. No patient is affected. Do you still need an ethics committee?

Your medical partner has to ask it for advice, because the data can be linked to people. You also need a legal basis for using the data and a safe place to work on them. It is not a clinical investigation, since no patient is treated differently.
:::
::::

## From an idea to an approved product {#product}

### The ladder of evidence

| Stage | The question | Usual study | Reporting guideline |
|:---|:-------|:------|:---|
| 1. Development | Does it work on data we have? | retrospective | TRIPOD+AI |
| 2. External test | Does it work elsewhere? | retrospective, other hospitals | TRIPOD+AI, STARD |
| 3. First use | Can people work with it? Is it safe? | small, prospective | DECIDE-AI [@vasey2022] |
| 4. Trial | Are patients better off? | randomised | CONSORT-AI [@liu2020] |
| 5. After launch | Is it still true? | monitoring | |

Lesson 2 covers how to judge each stage, Lesson 9 the last one. How far do real products get? Of 173 certified AI products for radiology in 2023, 66% had any peer-reviewed evidence (36% three years earlier). Only 31% had a study that went beyond accuracy, to decisions, patients or costs [@antonissen2026].

::: {.key}
An approved product has shown that it is safe enough and does what the label says. It has **not** automatically shown that patients live longer or that the hospital saves money.
:::

### Europe: the CE mark

Software with a medical purpose is a **medical device**. The law is the Medical Device Regulation, **MDR** [@mdr2017]. Everything hangs on the **intended purpose**: the use that the maker states on the label, in the instructions and in advertising. One sentence can turn the same network from a research toy into a class III product.

The class says how strict the check is: I, IIa, IIb, III. For software, **Rule 11** decides. Software that gives information for a diagnosis or a treatment decision is class IIa. It is IIb if a wrong decision can cause serious harm or an operation, and III if it can cause death or permanent damage. Software that monitors processes in the body is IIa, and IIb if a change in vital signs could mean immediate danger, as in intensive care. All other medical software is class I [@mdcg2025software]. From IIa on, an independent testing organisation named by the state, the **notified body**, has to check the product before it gets the **CE mark**.

### Europe: the AI Act

The **EU AI Act** is a second law on top [@aiact2024]. AI in a medical device is "high-risk" when the device needs a notified body [@mdcg2025interplay]. In plain words: class IIa and higher, yes; ordinary class I software, no. High-risk systems need, among other things, risk management, good training data, logging and human oversight.

The dates have changed. The original date was August 2027. A change of the law from July 2026 moved the duties for high-risk AI in products such as medical devices to **2 August 2028** [@omnibus2026]. A few hospital systems are high-risk without being a device, for example software that sorts patients in the emergency room. For these the date is 2 December 2027.

::: {.demo #mdrclass title="which rules does this product fall under?"}
:::

::: {.warn}
**This part is moving while you read.** In December 2026, the EU countries and the European Parliament each agreed on their version of a large MDR reform. The version of the countries takes medical devices out of the direct reach of the AI Act's high-risk chapter and puts the AI rules into the MDR instead. It also changes the software classes [@council2026]. Parliament's negotiator wants the AI rules inside the MDR too. The final talks start on 13 January 2027 [@pz2026]. Check the state before you quote it.
:::

AI that is made only for scientific research is outside the AI Act (Article 2(6)) [@aiact2024]. The rules on ethics and data still apply to you.

### The United States: the FDA

The US authority, the **FDA**, has three doors: **510(k)** (show that your device is as safe and effective as one that is already on the market), **De Novo** (new kind of device, low to moderate risk) and **premarket approval** (high risk, most evidence). As of September 2026, the FDA counted more than 1,700 authorised AI devices [@fda2026].

A study of 903 of them found that 97% came through the first door. A clinical performance study was reported for 56%, and 24% stated openly that none was done. Of the reported studies, 8% were prospective and 2% randomised [@windecker2025]. "FDA cleared" is a permission to sell, not a prize for good science.

:::: {.check}
::: {.q}
The same network measures the volume of a brain tumour. Version A says "for research use only". Version B says "supports the decision to operate". What changes?

The intended purpose. A is not a medical device as long as nobody uses it for care. B gives information for a treatment decision with serious consequences, so it is at least class IIb. It needs a notified body and counts as high-risk under the AI Act.
:::

::: {.q}
A start-up writes "CE-certified, so clinically proven". What is wrong?

The certificate shows safety, performance for the stated purpose, and a working quality system. Many certified products have no published study that shows a benefit for patients.
:::
::::

## Data you can get today {#datasets}

Until the ethics vote is there, start with public data.

| Dataset | What is in it | Access |
|:---|:-------|:-----|
| **MIMIC-IV** | Records of 364,627 patients of one Boston hospital, 94,458 ICU stays [@mimiciv2024] | credentialed |
| **MIMIC-CXR** | 377,110 chest X-rays with the original reports, same hospital, can be linked [@mimiccxr2019] | credentialed |
| **eICU** | More than 200,000 ICU stays from many US hospitals [@eicu2018] | credentialed |
| **PTB-XL** | 21,799 ECGs of 10 seconds in the current version (21,837 in the paper), labelled by up to two cardiologists [@ptbxl2020] | open, CC BY |
| **ChestX-ray14** | 112,120 frontal chest X-rays, labels from text mining [@wang2017; @oakdenrayner2020] | open |
| **CT-RATE** | 25,692 chest CT scans from 21,304 patients, with reports [@ctrate2026] | form on Hugging Face, non-commercial |
| **TotalSegmentator** | More than 1,200 CT scans with over 100 outlined structures [@totalseg2023] | open |
| **TCIA** | Archive of many cancer imaging collections [@tcia2013] | mostly open, look at each licence |
| **TCGA** | Genomics and tissue slides of many cancer types [@tcga2013] | processed data open, raw DNA on application [@gdc2026] |
| **fastMRI** | Raw MRI signals of knee, brain and prostate [@fastmri2018] | online form with your institution |
| **UK Biobank** | 500,000 volunteers: imaging, genes, blood, records [@sudlow2015] | application with a fee |

### The credentialed ones: three steps first

For MIMIC and eICU you have to pass three steps on the platform PhysioNet:

1. **Become a credentialed user.** You enter who you are and where you work. Students and postdocs must name their supervisor as reference [@mimicstart2026].
2. **Take a course on research with human data.** It is the online course "Data or Specimens Only Research" from CITI. Register with the affiliation "Massachusetts Institute of Technology Affiliates", otherwise you may have to pay. Upload the **report**, not the certificate [@citi2026].
3. **Sign the data use agreement** of each dataset. You promise not to try to identify anybody, and not to share the data.

::: {.warn}
**Read the agreement before you send anything to a chatbot.** It forbids giving the data to third parties. PhysioNet says clearly that this includes ChatGPT and the usual programming interfaces of such companies. The same page names services that are allowed [@physionetgpt2023].
:::

**UK Biobank** normally works with a project application, a signed contract and a fee, and you work on its own platform. But on 24 December 2026 its portal said that no new applications are accepted, because the platform is closed [@ukb2026]. Lesson 11 tells what happened. Don't build a plan on it without checking.

:::: {.check}
::: {.q}
You find a great result on MIMIC-IV. What can't you say yet?

That it works anywhere else. All patients come from one hospital in Boston. eICU, with many hospitals, is the usual next test for intensive care.
:::

::: {.q}
A classmate asks for your copy of MIMIC-CXR, to save time. What do you answer?

No. Everybody signs for themselves. Sharing breaks the agreement, and it can cost you and your group the access.
:::
::::

## Where this shows up in Rückert's lab {#lab}

Put recent work of the group on the path of section 2, and you see that it covers almost every step:

| Step on the path | Work | In one line |
|:---|:-----|:-------|
| Tests and differential | Pan and colleagues, DDX-TRACE [@pan2026ddx] | 191 hard cases from neuroradiology. The model must ask for each scan and update its list of diagnoses, like a doctor. Right final answers often hide a poor path. |
| Reading a full study | Shen and colleagues, MedFlowBench [@shen2026flow] | Agents work in a real image viewer and must show the slice and place that support their answer. |
| Intensive care | Shen and colleagues, RealICU [@shen2026icu] | Labels from senior doctors who know how the stay ended, instead of "what was done at the time" (Paper P4). |
| Treatment history | Moll and colleagues [@moll2026] | 811 myeloma patients (a blood cancer) with 44,962 documents: can an agent answer questions over 25 years of records? |
| The whole path | Susetzky and colleagues, NOAH [@susetzky2026] | One generative model for images, curves, codes and notes from the MIMIC family. |
| Healthy people | Zhang and colleagues, ViTa [@zhang2025vita] | Heart MRI plus table data of 42,000 UK Biobank participants. |

RealICU is worth a second look now. Its main idea is a label question from section 4: what doctors **did** is not always what was **right**.

## Open research questions {#open}

::: {.research title="how much of a record model is the doctor's worry?"}
**Unsolved:** In 2018, the mere order of a lab test predicted survival for most tests [@agniel2018]. Today's large record models see every order and every timestamp. How much of their skill comes from these traces, and how much from the values?

**Why it is hard:** the value itself influences what is ordered next.

**A first small study:** take MIMIC-IV and three common tasks (death, long stay, return to hospital). Train one simple model only on *which* tests were ordered and *when*, with all results removed. Compare it with published results. If the gap is small, the benchmark measures how well a model reads the staff.
:::

::: {.research title="does the source of the label change which model wins?"}
**Unsolved:** We know that labels from reports and labels from images disagree [@jain2021]. Is the order of the models the same under both kinds of labels?

**Why it is hard:** test sets with several label sources are small, so rankings are uncertain anyway (Lesson 2).

**A first small study:** take a public chest X-ray test set that has reports and labels from several radiologists. Score ten public models against each label source, with bootstrap intervals for the ranks. Report for which findings the winner changes.
:::

::: {.research title="who is moved to the back of the list?"}
**Unsolved:** Triage tools are judged by the average time they save. The cost falls on the urgent cases that they miss. If a model misses more in one patient group, this group waits longer than before. A review from 2026 asks who waits longer [@mitre2026]. To get from a gap in sensitivity to a gap in minutes, you need a model of the queue, not only a table of subgroups.

**Why it is hard:** the effect depends on the length of the list, which is different in every hospital.

**A first small study:** take published sensitivities per subgroup for chest X-ray models, put them into a queue simulation, and show from which workload on a small gap in sensitivity becomes a large gap in waiting time. Test the "maximum wait" rule as a repair.
:::

## Final check {#final}

:::: {.check}
::: {.q}
Explain to a doctor, in two sentences, why you want to look at 100 cases together before training a model.

For example: "The computer learns from the answers we give it, and I can't see which of them are wrong. In an hour you can show me which cases don't belong here and which ones even experts would argue about."
:::

::: {.q}
A model predicts from the first hour of data whether an emergency patient will need intensive care. List the points on the path where the training data could fool you.

Good answers: tests ordered because of suspicion; diagnosis codes written at the end of the stay; patients who were moved to another hospital and look healthy; "intensive care" also depends on free beds.
:::

::: {.q}
Your group wants to publish a tool that marks suspicious spots on skin photos for people at home. Is it a medical device? Which class would you expect, and what follows?

Yes, if its purpose is to help find skin cancer: that is information for a diagnosis. The situation can be critical, so class IIb or III is likely. It needs a notified body and is high-risk under the AI Act. As a pure research demo without this purpose, it would not be a device.
:::

::: {.q}
A radiologist says: "Your detector finds nodules of 2 mm that I never report." Is that good?

Not by itself. Each reported nodule can lead to more scans, worry and even surgery. Ask what happens to such patients today, and whether finding them early changes anything. This is the overdiagnosis problem.
:::
::::

## Cheat sheet {#cheat}

| Term | One line |
|:----|:----------|
| Differential diagnosis | The list of possible causes. Sorted by probability and by harm. |
| Screening / diagnosis / prognosis | Healthy people / people with symptoms / the future course. |
| Predictive marker | Says who benefits from a treatment. Not the same as prognostic. |
| Lead time, overdiagnosis | Two ways in which survival rises and nobody lives longer. |
| PACS, EHR (KIS), LIS | Archives for images, the patient record, the laboratory. |
| DICOM, FHIR | Containers for images and for records. |
| ICD-10, SNOMED CT, LOINC | Codes for diagnoses, for clinical terms, for measurements. |
| Reference standard | The best available truth. Ask who made it and with what information. |
| Label leakage | The input contains something that was only known later. |
| Triage | Changing the order. Helps only when there is a list. |
| Intended purpose | The sentence that decides whether software is a device, and which class. |
| CE mark, notified body | European permission to sell; outside check from class IIa on. |
| AI Act, high-risk | Applies to devices that need a notified body, from 2 August 2028 (as of December 2026). |
| 510(k) | The usual US door: as safe and effective as an older device. |
| Credentialed access | Identity check, course, signed agreement. Needed for MIMIC. |

## Go further {#further}

- **One course:** MIT's [Machine Learning for Healthcare](https://ocw.mit.edu/courses/6-s897-machine-learning-for-healthcare-spring-2019/), free videos. Watch lecture 2, "Overview of Clinical Care", and lecture 11, "Differential Diagnosis". From 2019, but hospitals change slowly.
- **One classic:** Gigerenzer and colleagues on health statistics [@gigerenzer2007]. The best text on how doctors, patients and journalists misread numbers. No maths needed.
- **One field study:** the paper on the eye clinics in Thailand [@beede2020]. Read it as a model for how to look at a workflow before you build for it.
- **One market view:** the [Health AI Register](https://healthairegister.com) lists AI products sold in Europe with their class and their evidence. Pick one product and look for its studies.
- **One dataset to begin with:** PTB-XL [@ptbxl2020]. Open today, small enough for a laptop, with label quality documented by its authors.
