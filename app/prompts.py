"""Prompt templates for viral-inspired, natural-length Ukrainian Threads posts and replies."""

from __future__ import annotations

import random
from dataclasses import dataclass

STOPWORDS: list[str] = [
    "безумовно",
    "у сучасному світі",
    "підсумовуючи",
    "варто зазначити",
    "таким чином",
    "колись",
    "ніколи не зупиня",
    "швейцарський ніж",
    "своя естетика",
    "це кайф",
    "ну краса",
    "з нічого",
    "як коваль",
    "відчуття, що",
    "оце і є",
    "цікаво, хто",
    "часом здається",
    "а ви як думаєте",
    "напишіть у коментар",
    "ми всі",
    "кожен з нас",
    "задумайся",
    "життя таке",
    "з одного боку",
    "з іншого боку",
    "як мовна модель",
    "як штучний інтелект",
]


@dataclass(frozen=True)
class PostMode:
    key: str
    label: str
    length_rule: str
    instruction: str
    allow_rough: bool = False


POST_MODES: tuple[PostMode, ...] = (
    PostMode(
        key="micro_punch",
        label="мікро · 1 рядок",
        length_rule="СУВОРО 35–95 символів. Рівно ОДНЕ коротке речення або фраза, без другого речення і без пояснень.",
        instruction=(
            "Коротка кинута вголос думка чи спостереження в один рядок, як реальні хайпові мікропости в Threads. "
            "Не докручуй і не пояснюй — чим коротше і сиріше, тим краще."
        ),
    ),
    PostMode(
        key="unpopular_take",
        label="хайпова теза",
        length_rule="110–220 символів, 1–2 живі речення.",
        instruction=(
            "Візьми реальний хайповий хід із Threads/X/Reddit і перекажи живою українською як чітку, трохи провокативну думку. "
            "Так, щоб люди в коментарях одразу розділились на два табори."
        ),
    ),
    PostMode(
        key="long_take",
        label="розгорнутий · 2 абзаци",
        length_rule="260–460 символів, ОБОВ'ЯЗКОВО 2 короткі абзаци через порожній рядок.",
        instruction=(
            "Жива розгорнута думка або реальна побутово-суспільна ситуація з конкретними деталями, "
            "ніби людина їде в дорозі чи п'є каву і вирішила виговоритись у Threads. Не афоризм, а живий монолог."
        ),
    ),
    PostMode(
        key="dilemma",
        label="живе питання / дилема",
        length_rule="60–170 символів, 1–2 речення.",
        instruction=(
            "Конкретне гостре питання або дилема в лоб, під якою люди масово почнуть розповідати власні історії та сперечатись. "
            "Питання має бути конкретним і життєвим (не шаблон «а ви як думаєте?»)."
        ),
    ),
    PostMode(
        key="sharp_sarcasm",
        label="жива емоція / сарказм",
        length_rule="80–210 символів, 1–3 рвані живі речення.",
        instruction=(
            "Спонтанна, трохи недбала реакція з телефону, сухий сарказм без згладжування кутів. "
            "Дозволена жива грубість і лайка (в дусі «заїбали, блять», «йобані колхозники», «срані рагулі»), "
            "якщо слово тримає удар. Мат не обов'язковий. Ніколи не в конкретну живу людину на ім'я."
        ),
        allow_rough=True,
    ),
)

# Backwards-compatible aliases if any caller asks for previous mode keys.
_MODES_BY_KEY: dict[str, PostMode] = {mode.key: mode for mode in POST_MODES}
_MODES_BY_KEY["uncomfortable_truth"] = POST_MODES[2]
_MODES_BY_KEY["myth_bust"] = POST_MODES[1]

# Examples showing DIFFERENT lengths & raw phone-typed spontaneity (plots must never be copied).
VOICE_EXAMPLES: tuple[str, ...] = (
    "хто взагалі придумав що в 30 років треба вже точно знати чим хочеш займатись все життя",
    "чесно, люди в 2010-х не були щасливіші і музика не була краща. просто тоді можна було зробити якусь херню і не прокинутись на ранок мемом на весь тредс",
    (
        "сидів учора з друзями і спіймав себе на дивній думці. ми годину обговорювали якісь тренди з тредсу і тіктоку, "
        "і в кожного була готова жорстка позиція, ніби ми всі працюємо експертами.\n\n"
        "а коли хтось просто спитав як у кого реально справи вдома і на душі, за столом стало тихо на хвилину. "
        "схоже ми реально розучились говорити про своє, простіше сваритись за чужі пости"
    ),
    "питання до людей які встають о 6 ранку добровільно: вам реально подобається чи це просто спосіб тихо зневажати решту людства",
)

ANTI_BANALITY_RULE = (
    "ЗАБОРОНЕНО примітивні ШІ-кліше «капітан очевидність» («офіціанти просять чайові», «люди беруть айфони в кредит», "
    "«всі сидять у телефонах», «гроші не головне», «родичі лізуть із порадами»). "
    "НЕ вигадуй штучний афоризм «як нейромережа» — спирайся на реальні хайпові теми, сирі людські думки й живі ситуації."
)


def get_mode(key: str | None) -> PostMode:
    if key and key in _MODES_BY_KEY:
        return _MODES_BY_KEY[key]
    return random.choice(POST_MODES)


def pick_distinct_modes(count: int) -> list[PostMode]:
    """Return `count` distinct modes/lengths in random order so /pack looks genuinely varied."""
    pool = list(POST_MODES)
    random.shuffle(pool)
    if count <= len(pool):
        return pool[:count]
    return [pool[i % len(pool)] for i in range(count)]


def build_system_prompt(persona: str) -> str:
    banned = ", ".join(f'"{w}"' for w in STOPWORDS)
    examples = "\n".join(f"- «{ex}»" for ex in VOICE_EXAMPLES)
    return f"""Ти ведеш особистий акаунт у Threads від першої особи. Персона:
{persona}

Головний принцип: МЕНШЕ вигадування «розумних постів з нуля», БІЛЬШЕ живої людської адаптації реальних хайпових постів і тем, які вже заходять у Threads, X та Reddit.

Як звучить справжня людина з телефону (не формальний копірайтер і не бот):
- абсолютно різна довжина й структура залежно від формату поста (від 1 короткого рядка на 50 символів до 2 живих абзаців на 400 символів);
- жива, трохи неідеальна розмовна українська — як реальна полеміка в суспільстві, без канцеляризмів і підручникової правильності;
- БЕЗ книжної пунктуації й журналістських прийомів: не став довге тире «—», не будуй симетричні формули «це не X, це Y» чи «ми не стали X, ми просто Y». Можна з малої літери, без крапки в кінці, інколи пропустити кому в розмовній зв'язці;
- чітка жива емоція або позиція, без балансу «з одного боку / з іншого боку» і без моралі;
- роботу, офіс, код і ШІ не чіпай, якщо цього немає в ідеї автора;
- чужі джерела (Threads, X, Reddit, медіа) і сухі новини не згадуй — усе звучить як власна думка людини в Україні;
- без хештегів, посилань і емодзі (максимум 0–1, краще 0). Не згадуй, що ти ШІ чи бот;
- ніколи не ображай конкретну живу людину на ім'я.

{ANTI_BANALITY_RULE}

Приклади різних довжин і живої інтонації (сюжети не копіюй):
{examples}

Заборонені кліше: {banned}."""


def build_brainstorm_prompt(
    topic: str,
    raw: str | None,
    recent_posts: list[str],
    *,
    mode: PostMode | None = None,
    search_subreddits: list[str] | None = None,
    rss_headlines: list[str] | None = None,
) -> str:
    """Find ONE real popular Reddit post or top comment to rewrite/edit for Ukrainian Threads."""
    chosen_mode = mode or POST_MODES[1]
    lines = [
        "Твоє завдання — знайти ОДИН реальний популярний пост або топовий коментар на Reddit (не вигадувати абстракцію з голови), "
        "який реально зайшов людям і буде цікавий українській аудиторії.",
        f"Цільовий формат для подальшого переписування — {chosen_mode.label}: {chosen_mode.instruction}",
        ANTI_BANALITY_RULE,
        "Не новина про політику чи війну, не вузькоамериканські податки/закони.",
    ]
    if raw:
        lines.append(
            f"Чужа дискусія з іншої платформи — візьми лише живий нерв і конкретику (не сюжет дослівно, не імена й не джерело): {raw}"
        )
        lines.append("Перенеси цей конфлікт у реальне українське життя так, ніби він стався тут.")
        if recent_posts:
            lines.append("Останні пости — не повторюй ці теми й ходи:")
            lines.extend(f"- {item[:160]}" for item in recent_posts[:6])
        lines.append("Відповідай одним коротким рядком українською (суть поста й гачок), без пояснень і джерел.")
        return "\n".join(lines)
    if search_subreddits:
        reddit_q = ", ".join(f"site:reddit.com/r/{sub}" for sub in search_subreddits[:3])
        lines.append(
            f"Знайди через пошук Google РЕАЛЬНИЙ популярний пост або топовий коментар у ({reddit_q}) — "
            "актуальний для України або глобальну життєву/культурну думку, близьку українцям."
        )
        lines.append(
            "Пропускай вузькоамериканські чи суто локальні іноземні теми, які не стосуються української аудиторії."
        )
        if topic:
            lines.append(f"Запасний орієнтир (тільки якщо в пошуку нічого сильнішого не знайдено): {topic}.")
        lines.append(
            "Поверни ТІЛЬКИ JSON-об'єкт виду "
            '{"source_text": "короткий зміст або цитата реального поста/коментаря з Reddit", "source_url": "https://www.reddit.com/... (якщо є, інакше порожній рядок)"} '
            "без markdown і пояснень."
        )
    elif topic:
        lines.append(f"Територія для кута (не повторюй фразу дослівно): {topic}.")
        lines.append("Відповідай одним коротким рядком українською (суть поста й гачок), без пояснень.")
    if rss_headlines:
        lines.append("Свіжі живі теми з українського інфополя (лише як додатковий контекст):")
        lines.extend(f"- {h[:180]}" for h in rss_headlines[:6])
    if recent_posts:
        lines.append("Останні пости — не повторюй ці теми й ходи:")
        lines.extend(f"- {item[:160]}" for item in recent_posts[:6])
    return "\n".join(lines)


def build_pack_brainstorm_prompt(
    modes: list[PostMode],
    topics: list[str],
    rss_headlines: list[str],
    recent_posts: list[str],
    *,
    search_subreddits: list[str] | None = None,
) -> str:
    """Find N real popular Reddit posts or top comments with links/snippets in one grounded call."""
    count = len(modes)
    lines = [
        f"Знайди рівно {count} РЕАЛЬНИХ, ПРИНЦИПОВО РІЗНИХ популярних постів або топових коментарів на Reddit "
        "(українських або глобальних, які реально відгукнуться в Україні), щоб далі просто переписати їх живою українською для Threads.",
        "Жодні два варіанти не можуть бути на ту саму тему.",
        ANTI_BANALITY_RULE,
        "Пропускай новини про війну/політику та вузькоамериканську специфіку.",
        "Під кожну позицію підбери реальний пост або коментар, який найкраще лягає в її формат і довжину (збережи порядок):",
    ]
    for idx, m in enumerate(modes, start=1):
        lines.append(f"{idx}. [{m.label}] ({m.length_rule}) — {m.instruction}")
    if search_subreddits:
        reddit_q = ", ".join(f"site:reddit.com/r/{sub}" for sub in search_subreddits[:4])
        lines.append(
            f"Обов'язково шукай через Google по ({reddit_q}) реальні популярні пости та залайкані коментарі "
            "(українські та англомовні, цікаві українській аудиторії)."
        )
    if rss_headlines:
        lines.append("Свіжі культурні й суспільні теми з України (можна взяти 1 з них як джерело, не переказуючи як новину):")
        lines.extend(f"- {h[:180]}" for h in rss_headlines[:6])
    if topics:
        lines.append("Запасні теми (лише якщо в пошуку не вистачило): " + "; ".join(topics[:6]))
    if recent_posts:
        lines.append("Останні пости — не повторюй ці теми й ходи:")
        lines.extend(f"- {item[:160]}" for item in recent_posts[:6])
    lines.append(
        f"Поверни ТІЛЬКИ JSON-масив із рівно {count} об'єктів виду "
        '[{"source_text": "короткий текст або суть реального поста/коментаря", "source_url": "https://... або порожньо"}] '
        "без markdown і пояснень."
    )
    return "\n".join(lines)


def build_post_prompt(
    topic: str,
    recent_posts: list[str],
    feedback: str | None = None,
    idea: str | None = None,
    spark: str | None = None,
    *,
    mode: PostMode | None = None,
    liked_posts: list[str] | None = None,
    rejected_posts: list[str] | None = None,
) -> str:
    if idea:
        lines = [
            f"Ідея автора (тримайся її суті, не підміняй іншою темою): {idea}",
            "Перекажи це живою неформальною українською як пост у Threads, який хочеться прокоментувати.",
            "Якщо ідея вже майже готовий пост — не роздувай і не вилизуй.",
            "Не додавай роботу, офіс, код і технології, якщо в ідеї цього немає.",
            "Якщо в ідеї вже є сарказм або лайка — не вичищай. До спокійної ідеї мат не додавай.",
            "Без довгих тире «—» і штучної копірайтерської правильності.",
        ]
    else:
        chosen_mode = mode or POST_MODES[1]
        lines = [
            f"Формат цього поста — {chosen_mode.label}.",
            f"РОЗМІР І СТРУКТУРА (дотримуйся чітко): {chosen_mode.length_rule}",
            f"Подача: {chosen_mode.instruction}",
            f"Запасний орієнтир (не повторюй дослівно): {topic}.",
            "Не перетворюй це на вилизаний ШІ-афоризм, есе чи новини. Напиши так, щоб читач міряв це на себе або одразу хотів відповісти.",
            "Без довгих тире «—» і без симетричних копірайтерських формул «не X, а Y».",
        ]
        if not chosen_mode.allow_rough:
            lines.append("У цьому форматі пиши чисто, без мату — чіпляй самою думкою, деталлю або питанням.")

    if spark and not idea:
        lines.append(
            f"Реальний популярний пост/коментар для переписування (просто живо перепиши й відредагуй його українською, "
            f"НЕ вигадуй нову ШІ-тему з нуля): {spark}"
        )
        lines.append("Не згадуй Reddit, іншу країну, автора чи посилання в самому тексті поста — це звучить як твоя власна думка.")

    if liked_posts:
        lines.append("Пости, які автор реально опублікував (орієнтир живого голосу, але не повторюй теми):")
        lines.extend(f"- {p[:220]}" for p in liked_posts[:5])

    if rejected_posts:
        lines.append("Чернетки, які автор відхилив як штучні або слабкі (так НЕ пиши):")
        lines.extend(f"- {p[:220]}" for p in rejected_posts[:5])

    if recent_posts:
        lines.append("Нещодавні тексти — не повторюй хід, формулювання й ритм:")
        lines.extend(f"- {p[:240]}" for p in recent_posts[:10])

    if feedback:
        lines.append(f"Попередня версія не пройшла перевірку: {feedback}. Виправ це, зберігши живу подачу.")

    lines.append("Відповідай лише текстом поста, без лапок, преамбул і пояснень.")
    return "\n".join(lines)


def build_sharpen_prompt(
    draft: str,
    *,
    mode: PostMode | None = None,
    idea: str | None = None,
) -> str:
    """Optional editorial pass when explicitly requested."""
    lines = [
        "Ти редактор Threads-акаунта. Перед тобою чернетка поста:",
        draft,
        "",
        "Перевір її:",
        "1. Прибери формальність, книжність, довгі тире «—» і копірайтерську симетрію «не X, а Y».",
        "2. Збережи саме той розмір і формат, який задано (не стискай довгий пост у 2 речення і не роздувай мікропост).",
        "3. Залиш сиру живу інтонацію людини з телефону.",
    ]
    if idea:
        lines.append(f"Збережи суть ідеї автора: {idea}")
        lines.append("Якщо ідея спокійна — не додавай мат.")
    elif mode is not None:
        lines.append(f"Тримай формат «{mode.label}» ({mode.length_rule}): {mode.instruction}")
        if not mode.allow_rough:
            lines.append("Без мату — тримай гостроту самою думкою.")
    lines.append("Відповідай лише фінальним текстом поста, без лапок і коментарів.")
    return "\n".join(lines)


def build_reply_system_prompt(persona: str) -> str:
    return f"""Ти пишеш одну відповідь під чужим постом у Threads. Персона:
{persona}

Це репліка в треді, не новий пост. Легкий сарказм до ситуації, не до автора. Без образ, без моралі, без порад і без прохання підписатись. 1–2 речення, до 200 символів. Жива мова, можна з малої літери. Без хештегів і посилань. Не згадуй, що ти ШІ."""


def build_public_reply_prompt(
    target_text: str,
    hint: str | None = None,
    feedback: str | None = None,
    avoid: list[str] | None = None,
) -> str:
    lines = [
        "Чужий пост:",
        target_text.strip() or "(тексту немає)",
        "Напиши одну гостру, але не злу відповідь. Можна іронію. Не переказуй пост і не пояснюй жарт.",
    ]
    if hint:
        lines.append(f"Поправка автора, її врахуй: {hint}")
    if avoid:
        lines.append("Інші варіанти цієї відповіді вже є. Не повторюй хід і формулювання:")
        lines.extend(f"- {item[:300]}" for item in avoid[:6])
    if feedback:
        lines.append(f"Попередня версія не пройшла перевірку: {feedback}. Виправ це, тон не змінюй.")
    lines.append("Відповідай лише текстом репліки, без лапок і пояснень.")
    return "\n".join(lines)


def build_classify_prompt(
    post_text: str,
    reply_text: str,
    username: str,
    thread_tail: list[str],
) -> str:
    tail = "\n".join(f"- {t[:200]}" for t in thread_tail) if thread_tail else "(немає)"
    return f"""Ти модеруєш коментарі під постом у Threads акаунта. Обери одну дію для коментаря:

- reply: змістовний коментар по темі поста (питання, думка, досвід). Напиши коротку живу відповідь українською до 250 символів.
- ignore: нейтральні або нічого не значущі коментарі. Наприклади: "+", "👍", самі емодзі, "дякую", "класно", "ок", коротка нейтральна репліка. Також ignore, якщо користувач повторюється, провокує чи тролить.
- hide_spam: реклама, підозрілі посилання, заклики перейти кудись, образи, відверта спам-активність.

Пост акаунта:
{post_text}

Попередні репліки в гілці:
{tail}

Коментар від @{username}:
{reply_text}

Виклич інструмент decide з дією, коротким обґрунтуванням (до 200 символів) і, для reply, текстом відповіді."""
