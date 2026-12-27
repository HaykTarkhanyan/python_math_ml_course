// Every sentence of the page, in both languages. The server sends codes (too_many, trees ...), the page finds the words here.
export const state = { me: null, language: "hy" };

export function setLanguage(language) {
  state.language = localStorage.language = language;
  document.documentElement.lang = language;
  document.title = t("title");
}

// The sentence with this name, and the values in it: {left} becomes values.left
export function t(name, values = {}) {
  return TEXTS[state.language][name].replace(/\{(\w+)\}/g, (_, key) => (typeof values[key] === "number" ? number(values[key]) : values[key]));
}

export function topicName(topic) {
  return TOPICS[state.language][topic];
}

export function problem(code) {
  const words = PROBLEMS[state.language];
  return Object.assign(new Error(words[code] ?? words.broken), { code });
}

// These two only the owner can fix, so the page shows where to write
export const TELEGRAM = "https://t.me/metric_academy";
export const ASK_THE_OWNER = ["allowance", "unavailable"];

export function number(value) {
  return state.language === "hy" ? String(value).replace(".", ",") : String(value);
}

// 2.847 -> "2.84": never more than there really is
export function dollars(value) {
  const text = (Math.floor(value * 100 + 1e-6) / 100).toFixed(2);
  return state.language === "hy" ? text.replace(".", ",") : text;
}

// What something has cost, in the unit that reads best: 0.0004 -> "less than 0.1 cents", 0.156 -> "15.6 cents", 1.2 -> "1.20 dollars"
export function price(value) {
  if (value >= 1) return t("in_dollars", { n: dollars(value) });
  const cents = Math.round(value * 1000) / 10;
  return cents < 0.1 ? t("almost_nothing") : t("in_cents", { n: cents });
}

export function date(value) {
  const day = new Date(value);
  const two = (n) => String(n).padStart(2, "0");
  return `${two(day.getDate())}.${two(day.getMonth() + 1)}.${day.getFullYear()}, ${two(day.getHours())}:${two(day.getMinutes())}`;
}

const TEXTS = {
  hy: {
    title: "Փորձնական հարցազրույց",
    notice: "Այստեղ ամեն ինչ ստեղծել է արհեստական բանականությունը (Claude Code), նույնիսկ ընկերությունների հարցերը, և ոչ ոք դա չի ստուգել։",
    menu_practice: "Պարապել",
    menu_jobs: "Աշխատանքներ",
    menu_questions: "Հարցեր",
    menu_progress: "Առաջընթաց",
    light: "Լուսավոր",
    dark: "Մուգ",
    waiting: "Սպասեք...",

    // before the door
    welcome_title: "Պատրաստվեք մեքենայական ուսուցման հարցազրույցի",
    welcome_lead: "Հարցեր է տալիս արհեստական բանականությունը, Դուք պատասխանում եք ձայնով կամ գրավոր։ Հետո կետ առ կետ տեսնում եք, թե Ձեր պատասխանում ինչ կար և ինչ էր պակասում։",
    sign_in_google: "Մուտք Google-ով",
    sign_in_demo: "Մուտք փորձնական հաշվով",
    sign_in_note: "Google-ից ստանում ենք միայն Ձեր անունը, ոչ թե էլ. փոստի հասցեն։",
    login_failed: "Մուտքը չստացվեց։ Նորից փորձեք։",
    example_question: "Ի՞նչ է overfitting-ը, և ինչպե՞ս կնկատեք, որ մոդելն այդ խնդիրն ունի։",
    example_answer: "Մոդելն անգիր է անում training տվյալները։ Training-ի սխալը փոքր է, իսկ test-ինը՝ մեծ։",
    example_1: "Սովորում է training տվյալների աղմուկը",
    example_2: "Training-ի սխալը փոքր է, validation-ինը՝ մեծ",
    example_3: "Երևում է միայն նոր տվյալների վրա",
    example_4: "Ինչպես պայքարել դրա դեմ",
    code_title: "Մնաց մեկ քայլ, {name}",
    code_lead: "Գրեք դասընթացի ծածկագիրը։ Այն մեր Telegram խմբում է, և պետք կգա միայն այս մեկ անգամ։",
    code: "Դասընթացի ծածկագիր",
    code_send: "Մտնել",

    // practice
    practice_title: "Ի՞նչ եք ուզում պարապել",
    unfinished: "Կիսատ է մնացել. {topics}",
    go_on: "Շարունակել",
    for_which_job: "Ո՞ր աշխատանքի համար",
    no_job: "Առանց կոնկրետ աշխատանքի",
    add_job: "Ավելացնել աշխատանք",
    which_topics: "Թեմաներ",
    all: "Բոլորը",
    for_this_job: "Այս աշխատանքի համար",
    weak_ones: "Որտեղ թույլ եմ",
    none: "Ոչ մեկը",
    how: "Ինչպե՞ս",
    live: "Կենդանի զրույց",
    live_note: "Խոսում եք, ինչպես իրական հարցազրույցում։ Կարող եք ընդհատել և հարցեր տալ։",
    voice: "Հարց առ հարց, ձայնով",
    voice_note: "Լսում եք հարցը, պատասխանում ձայնով և ուղղում գրի առնված տեքստը։",
    typed: "Հարց առ հարց, գրավոր",
    typed_note: "Առանց խոսափողի և առանց շտապելու։",
    how_many: "Քանի՞ հարց",
    about: "Մոտ {minutes} րոպե, մոտ {cents} ցենտ",
    about_free: "Մոտ {minutes} րոպե, գրեթե անվճար",
    left: "Այս ամիս մնացել է {dollars} դոլար",
    begin: "Սկսել հարցազրույցը",
    write_to_owner: "Գրել Telegram-ով",
    too_little: "Մնացած գումարն ամբողջ զրույցին չի բավականացնի. այն ավելի շուտ կավարտվի։",
    choose_topic: "Ընտրեք գոնե մեկ թեմա։",

    // the interview
    question_of: "Հարց {number} / {of}",
    follow_up_of: "Հարց {number} / {of}, լրացուցիչ հարց",
    your_answer: "Ձեր պատասխանը",
    send: "Ուղարկել պատասխանը",
    talk: "Խոսել",
    done: "Ավարտեցի",
    listen_again: "Նորից լսել հարցը",
    asking: "Լսեք հարցը։ Կարող եք սկսել խոսել, երբ ուզենաք։",
    listening: "Լսում եմ Ձեզ։ Երբ ավարտեք, սեղմեք «Ավարտեցի»։",
    writing_down: "Գրի եմ առնում Ձեր ասածը...",
    check_text: "Ահա թե ինչ լսեցի։ Եթե սխալ կա, ուղղեք, հետո ուղարկեք։",
    stop_here: "Ավարտել այստեղ",
    call_ready: "Պատրա՞ստ եք",
    call_ready_note: "Ականջակալներով ավելի լավ է։ Դիտարկիչը կխնդրի թույլ տալ խոսափողը։",
    call_join: "Միանալ",
    call_waiting: "Միացնում եմ...",
    call_listening: "Լսում եմ Ձեզ",
    call_speaking: "Խոսում է հարցազրույց վարողը, կարող եք ընդհատել",
    hang_up: "Ավարտել և լսել կարծիքը",
    wrapping_up: "Հարցազրույց վարողն ամփոփում է",
    rejoin: "Միանալ նորից և շարունակել",
    interviewer: "Հարցազրույց վարող",
    candidate: "Դուք",

    // the review
    review_title: "Ինչպես անցավ",
    whole_cost: "Այս հարցազրույցն արժեցավ {price}։",
    in_cents: "{n} ցենտ",
    in_dollars: "{n} դոլար",
    almost_nothing: "0,1 ցենտից էլ քիչ",
    points_of: "{of} կետից {got}",
    checking: "Պատասխանները համեմատում եմ լավ պատասխանի կետերի հետ։ Սա տևում է մի քանի վայրկյան։",
    check_again: "Նորից ստուգել",
    nothing_said: "Այս հարցազրույցում ոչ մի հարցի պատասխան չկա։",
    covered: "կա",
    partly: "մասամբ",
    missing: "չկա",
    you_said: "Ձեր խոսքերով՝ «{quote}»",
    object: "Ես սա ասել եմ",
    objected: "Հաշվեցինք, քանի որ Դուք չեք համաձայնել",
    take_back: "Հետ վերցնել",
    advice: "Խորհուրդ",
    lessons: "Որտեղ ենք սովորել",
    what_you_said: "Ինչ ասացիք",
    practise_again: "Նորից պարապել այս հարցը",
    conversation: "Ամբողջ զրույցը",
    new_interview: "Նոր հարցազրույց",
    delete_interview: "Ջնջել այս հարցազրույցը",
    really_delete: "Հաստա՞տ ջնջել",

    // jobs
    jobs_title: "Աշխատանքներ, որոնց պատրաստվում եք",
    jobs_lead: "Տեղադրեք աշխատանքի նկարագրությունը։ Կստանաք կարևոր թեմաները, հարցեր, որ կարող է տալ հենց այս ընկերությունը, և հարցեր, որ կարող եք տալ Դուք։",
    company_text: "Ընկերության մասին",
    company_hint: "Օրինակ՝ «Մեր մասին» էջի տեքստը։ Կարող եք նաև դատարկ թողնել։",
    job_text: "Աշխատանքի նկարագրություն",
    job_hint: "Պատճենեք հայտարարության ամբողջ տեքստը։",
    make_plan: "Կազմել պլանը",
    making_plan: "Կարդում եմ և կազմում պլանը, մոտ կես րոպե...",
    important_topics: "Կարևոր թեմաներ",
    company_questions: "Ինչ կարող են հարցնել",
    not_covered: "Սա էլ են ուզում, բայց մեր հարցերում չկա",
    ask_them: "Ինչ կարող եք հարցնել Դուք",
    pasted: "Տեքստերը, որոնցից կազմվել է պլանը",
    practise_job: "Պարապել այս աշխատանքի համար",
    delete_job: "Ջնջել այս աշխատանքը",

    // questions
    questions_title: "Բոլոր հարցերը",
    questions_lead: "Բացեք հարցը, նախ մտքում պատասխանեք, հետո նայեք կետերը։",
    filter_all: "Բոլորը",
    filter_weak: "Վատ անցածները",
    filter_new: "Դեռ չտրվածները",
    filter_empty: "Այստեղ հարց չկա։",
    show_points: "Ցույց տալ լավ պատասխանի կետերը",
    good_answer: "Լավ պատասխանում կա",
    practise_this: "Պարապել այս հարցը",
    last_time: "Վերջին անգամ",

    // progress
    progress_title: "Ձեր առաջընթացը",
    progress_empty: "Այստեղ կերևա, թե որ թեմաներն են լավ գնում, և որոնք արժե կրկնել։ Նախ մեկ հարցազրույց անցեք։",
    by_topic: "Ըստ թեմաների",
    bar_note: "Գիծը ցույց է տալիս, թե լավ պատասխանի կետերի որ մասն եք ասել՝ ամեն հարցի վերջին պատասխանում։",
    asked_of: "{of} հարցից տրվել է {asked}-ը",
    n_questions: "{n} հարց",
    difficulty_of: "Բարդությունը՝ {n} / 3",
    average_difficulty: "Միջին բարդությունը՝ {n} / 3",
    cheese_legend: "🧀 հեշտ, 🧀🧀 միջին, 🧀🧀🧀 բարդ",
    practised: "Պարապել եք {n} անգամ",
    history: "Հարցազրույցներ",
    not_finished: "կիսատ",
    not_checked: "դեռ չի ստուգվել",
    never_asked: "դեռ չի տրվել",
    went_well: "լավ",
    went_partly: "մասամբ",
    went_badly: "վատ",

    // account
    account_title: "Հաշիվ",
    money_title: "Գումար այս ամսվա համար",
    money_note: "Արհեստական բանականությունը գումար արժե։ Ամեն մեկն ամսական ունի {allowance} դոլար, և ամսվա սկզբին այն նորից լրիվ է։ Եթե շուտ վերջանա, գրեք դասախոսին Telegram-ով։",
    money_left: "Մնացել է {left} դոլար՝ {allowance}-ից",
    saved_title: "Ինչ ենք պահում",
    saved_note: "Պահում ենք Ձեր անունը, պատասխանների տեքստը և տեղադրած աշխատանքները։ Ձայնը չենք պահում։ Տեքստերը մշակում են OpenRouter-ի միջոցով հասանելի մոդելներ, ուստի անձնական տվյալներ մի գրեք։",
    more: "Ավելի մանրամասն",
    sign_out: "Դուրս գալ",
    delete_account: "Ջնջել հաշիվը և բոլոր տվյալները",
    really_delete_account: "Հաստա՞տ ջնջել ամեն ինչ",
  },
  en: {
    title: "Mock interview",
    notice: "Everything here is AI-generated (Claude Code), even the questions of the companies, and nobody has checked it.",
    menu_practice: "Practise",
    menu_jobs: "Jobs",
    menu_questions: "Questions",
    menu_progress: "Progress",
    light: "Light",
    dark: "Dark",
    waiting: "One moment...",

    // before the door
    welcome_title: "Get ready for a machine learning interview",
    welcome_lead: "An AI asks, you answer out loud or in writing. Then you see, point by point, what your answer had and what was missing.",
    sign_in_google: "Sign in with Google",
    sign_in_demo: "Sign in with the demo account",
    sign_in_note: "Google tells us only your name, not your email address.",
    login_failed: "The sign-in did not work. Try again.",
    example_question: "What is overfitting, and how would you notice it?",
    example_answer: "The model memorizes the training data. The training error is small, but the test error is large.",
    example_1: "It learns the noise of the training data",
    example_2: "Low training error, high validation error",
    example_3: "It only shows on new data",
    example_4: "What to do against it",
    code_title: "One more step, {name}",
    code_lead: "Enter the class code. It is in our Telegram group, and you need it only this once.",
    code: "Class code",
    code_send: "Come in",

    // practice
    practice_title: "What do you want to practise?",
    unfinished: "You stopped in the middle: {topics}",
    go_on: "Go on",
    for_which_job: "For which job?",
    no_job: "No particular job",
    add_job: "Add a job",
    which_topics: "Topics",
    all: "All",
    for_this_job: "For this job",
    weak_ones: "My weak ones",
    none: "None",
    how: "How?",
    live: "Live conversation",
    live_note: "You talk as in a real interview. You can interrupt and ask back.",
    voice: "Question by question, by voice",
    voice_note: "You hear the question, answer out loud and correct the text.",
    typed: "Question by question, typed",
    typed_note: "No microphone, no hurry.",
    how_many: "How many questions?",
    about: "About {minutes} minutes, about {cents} cents",
    about_free: "About {minutes} minutes, almost free",
    left: "You have ${dollars} left this month",
    begin: "Start the interview",
    write_to_owner: "Write on Telegram",
    too_little: "Your money will not last for the whole conversation. It will end sooner.",
    choose_topic: "Choose at least one topic.",

    // the interview
    question_of: "Question {number} of {of}",
    follow_up_of: "Question {number} of {of}, follow-up",
    your_answer: "Your answer",
    send: "Send the answer",
    talk: "Speak",
    done: "Done",
    listen_again: "Hear the question again",
    asking: "Listen to the question. You can start speaking whenever you want.",
    listening: "Listening. When you have finished, press Done.",
    writing_down: "Writing down what you said...",
    check_text: "This is what I heard. Correct it if something is wrong, then send it.",
    stop_here: "Stop here",
    call_ready: "Are you ready?",
    call_ready_note: "Headphones help. The browser will ask whether it may use your microphone.",
    call_join: "Join the call",
    call_waiting: "Connecting...",
    call_listening: "Listening to you",
    call_speaking: "The interviewer is speaking, you can interrupt",
    hang_up: "End it and hear the feedback",
    wrapping_up: "The interviewer is summing up",
    rejoin: "Join again and go on",
    interviewer: "Interviewer",
    candidate: "You",

    // the review
    review_title: "How it went",
    whole_cost: "This interview cost {price}.",
    in_cents: "{n} cents",
    in_dollars: "{n} dollars",
    almost_nothing: "less than 0.1 cents",
    points_of: "{got} of {of} points",
    checking: "Comparing your answers with the points of a good answer. This takes a few seconds.",
    check_again: "Check again",
    nothing_said: "No question was answered in this interview.",
    covered: "covered",
    partly: "partly",
    missing: "missing",
    you_said: "In your words: \"{quote}\"",
    object: "I did say this",
    objected: "Counted, because you objected",
    take_back: "Take it back",
    advice: "Advice",
    lessons: "Where we learned it",
    what_you_said: "What you said",
    practise_again: "Practise this question again",
    conversation: "The whole conversation",
    new_interview: "New interview",
    delete_interview: "Delete this interview",
    really_delete: "Really delete it?",

    // jobs
    jobs_title: "Jobs you prepare for",
    jobs_lead: "Paste a job description. You get the topics that matter, questions this very company could ask, and questions you could ask them.",
    company_text: "About the company",
    company_hint: "For example the text of its \"About us\" page. You can leave it empty.",
    job_text: "Job description",
    job_hint: "Copy the whole text of the posting.",
    make_plan: "Make my plan",
    making_plan: "Reading and making the plan, about half a minute...",
    important_topics: "Topics that matter",
    company_questions: "What they could ask",
    not_covered: "They also want this, but our questions do not cover it",
    ask_them: "What you could ask them",
    pasted: "The texts this plan was made from",
    practise_job: "Practise for this job",
    delete_job: "Delete this job",

    // questions
    questions_title: "All questions",
    questions_lead: "Open a question, answer it in your head first, then look at the points.",
    filter_all: "All",
    filter_weak: "Went badly",
    filter_new: "Never asked",
    filter_empty: "No questions here.",
    show_points: "Show the points of a good answer",
    good_answer: "A good answer contains",
    practise_this: "Practise this question",
    last_time: "Last time",

    // progress
    progress_title: "Your progress",
    progress_empty: "Here you will see which topics go well and which are worth another look. Have one interview first.",
    by_topic: "By topic",
    bar_note: "The bar shows how many points of a good answer you gave, in your latest answer to each question.",
    asked_of: "{asked} of {of} questions asked",
    n_questions: "{n} questions",
    difficulty_of: "Difficulty {n} of 3",
    average_difficulty: "Average difficulty {n} of 3",
    cheese_legend: "🧀 easy, 🧀🧀 medium, 🧀🧀🧀 hard",
    practised: "Practised {n}×",
    history: "Interviews",
    not_finished: "not finished",
    not_checked: "not checked yet",
    never_asked: "never asked",
    went_well: "well",
    went_partly: "partly",
    went_badly: "badly",

    // account
    account_title: "Account",
    money_title: "Money for this month",
    money_note: "The AI costs money. Everybody has ${allowance} a month, and at the beginning of the month it is full again. If it runs out earlier, write to the instructor on Telegram.",
    money_left: "${left} of ${allowance} left",
    saved_title: "What we keep",
    saved_note: "We keep your name, the text of your answers and the jobs you paste. We do not keep your voice. The texts are read by models reached through OpenRouter, so do not write personal data.",
    more: "More about it",
    sign_out: "Sign out",
    delete_account: "Delete my account and all my data",
    really_delete_account: "Really delete everything?",
  },
};

const TOPICS = {
  hy: {
    job: "Այս ընկերության հարցերը",
    foundations: "Հիմունքներ",
    features: "Feature-ներ",
    classification: "Կլասիֆիկացիա",
    trees: "Ծառեր",
    explain: "Մոդելի բացատրություն",
    time_series: "Ժամանակային շարքեր",
    clustering: "Clustering և PCA",
    neural_networks: "Նեյրոնային ցանցեր",
    vision: "Համակարգչային տեսողություն",
    llm: "LLM-ներ և agent-ներ",
    rag: "RAG",
    voice: "Ձայնային օգնականներ",
  },
  en: {
    job: "Questions of this company",
    foundations: "Foundations",
    features: "Features",
    classification: "Classification",
    trees: "Trees",
    explain: "Explaining models",
    time_series: "Time series",
    clustering: "Clustering and PCA",
    neural_networks: "Neural networks",
    vision: "Computer vision",
    llm: "LLMs and agents",
    rag: "RAG",
    voice: "Voice assistants",
  },
};

const PROBLEMS = {
  hy: {
    signed_out: "Նախ մուտք գործեք։",
    no_code: "Նախ գրեք դասընթացի ծածկագիրը։",
    wrong_code: "Ծածկագիրը սխալ է։ Նայեք Telegram խմբում։",
    allowance: "Այս ամսվա Ձեր գումարը սպառվել է։ Գրեք դասախոսին Telegram-ով, և կավելացնենք։ Հարցերն ու Ձեր պատասխանները կարող եք կրկնել նաև հիմա։",
    budget: "Այսօրվա ընդհանուր գումարը սպառվել է։ Վաղը նորից եկեք։",
    no_topic: "Ընտրեք գոնե մեկ թեմա։",
    too_many_jobs: "Արդեն տասն աշխատանք ունեք։ Նախ ջնջեք դրանցից մեկը։",
    bad_request: "Տեքստը չափազանց կարճ է կամ չափազանց երկար։",
    not_found: "Այսպիսի էջ չկա, կամ այն ջնջվել է։",
    not_finished: "Հարցազրույցը դեռ չի ավարտվել։",
    already_answered: "Այս հարցին արդեն պատասխանել եք։ Թարմացրեք էջը։",
    too_many: "Շատ արագ եք ուղարկում։ Մի րոպեից նորից փորձեք։",
    busy: "Մոդելը հիմա զբաղված է։ Քիչ հետո նորից փորձեք։",
    timeout: "Պատասխանը շատ ուշացավ։ Նորից փորձեք։",
    unavailable: "Արհեստական բանականության գումարը սպառվել է բոլորի համար։ Գրեք դասախոսին Telegram-ով։",
    broken: "Ինչ-որ բան խափանվեց։ Նորից փորձեք, Ձեր տեքստը տեղում է։",
    heard_nothing: "Ոչինչ չլսեցի։ Նորից խոսեք կամ գրեք պատասխանը։",
    too_long: "Ձայնագրությունը շատ երկար է։ Ավելի կարճ պատասխանեք։",
    no_microphone: "Խոսափողը հասանելի չէ։ Թույլատրեք այն դիտարկիչում կամ գրեք պատասխանը։",
    no_voice: "Հարցը հիմա հնարավոր չէ լսել։ Կարդացեք այն և պատասխանեք։",
    connection_lost: "Կապն ընդհատվեց։ Ասվածը պահված է, կարող եք շարունակել նույն տեղից։",
    no_connection: "Սերվերը չի պատասխանում։ Մի րոպեից նորից փորձեք։",
  },
  en: {
    signed_out: "Sign in first.",
    no_code: "Enter the class code first.",
    wrong_code: "This is not the code. Look in the Telegram group.",
    allowance: "You have used up your money for this month. Write to the instructor on Telegram and you will get more. You can still review the questions and your answers.",
    budget: "Today's money for everybody is used up. Come back tomorrow.",
    no_topic: "Choose at least one topic.",
    too_many_jobs: "You already have ten jobs. Delete one of them first.",
    bad_request: "The text is too short or too long.",
    not_found: "There is no such page, or it was deleted.",
    not_finished: "The interview is not over yet.",
    already_answered: "You have already answered this one. Reload the page.",
    too_many: "Too fast. Try again in a minute.",
    busy: "The model is busy right now. Try again in a moment.",
    timeout: "That took too long. Try again.",
    unavailable: "The money for the AI is used up for everybody. Write to the instructor on Telegram.",
    broken: "Something broke. Try again, your text is still here.",
    heard_nothing: "I heard nothing. Speak again, or type your answer.",
    too_long: "The recording is too long. Give a shorter answer.",
    no_microphone: "The microphone is not available. Allow it in the browser, or type your answer.",
    no_voice: "The question cannot be played right now. Read it and answer.",
    connection_lost: "The connection broke. What was said is saved, and you can go on from there.",
    no_connection: "The server does not answer. Try again in a minute.",
  },
};
