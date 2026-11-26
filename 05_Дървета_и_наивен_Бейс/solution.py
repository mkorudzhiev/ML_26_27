import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier, export_text

DATA = Path(__file__).resolve().parent / "data"
ATTRIBUTES = ["outlook", "temp", "humidity", "windy"]


def entropy(labels):
    """Ентропията -Σ pᵢ · log₂(pᵢ) на една колона с класове."""
    p = pd.Series(labels).value_counts(normalize=True).to_numpy()
    return float(-(p * np.log2(p)).sum())


def split_scores(data, attribute, target="play"):
    """Info(D), Info_A(D), Gain, SplitInfo и GainRatio за разделяне по един атрибут."""
    shares = data[attribute].value_counts(normalize=True)
    info_a = sum(share * entropy(data.loc[data[attribute] == value, target]) for value, share in shares.items())
    split_info = float(-(shares * np.log2(shares)).sum())
    gain = entropy(data[target]) - info_a
    return {"атрибут": attribute, "Info_A(D)": info_a, "Gain": gain, "SplitInfo": split_info,
            "GainRatio": gain / split_info}


def naive_bayes_scores(data, features, day, target="play"):
    """P(C) · Π P(xₖ | C) за всеки клас, с честоти без изглаждане."""
    scores = {}
    for label, group in data.groupby(target):
        score = len(group) / len(data)
        for feature in features:
            score *= (group[feature] == day[feature]).mean()
        scores[label] = score
    return pd.Series(scores)


def to_test_1(golf):
    # Колоната "day" има 14 различни стойности. След разделянето по нея всеки дял
    # съдържа един ден, т.е. е чист, затова Info_day(D) = 0 и печалбата е
    # най-голямата възможна: Gain = Info(D) = 0.940. За нов ден обаче този въпрос не
    # казва нищо, защото номерът му не се среща в данните.
    # SplitInfo наказва многото стойности: log₂(14) = 3.807, и GainRatio пада до
    # 0.247. Това все пак е повече от 0.156 за outlook. Коефициентът намалява
    # предимството на такива атрибути, но не винаги го премахва. Затова колони като
    # номер, име или дата на записа се махат преди обучението.
    days = golf.assign(day=range(1, len(golf) + 1))
    rows = [split_scores(days, attribute) for attribute in ["day"] + ATTRIBUTES]
    display(pd.DataFrame(rows).set_index("атрибут")[["Gain", "SplitInfo", "GainRatio"]].round(3))


def to_test_2():
    # Логистичната регресия има граница права. При XOR всяка права оставя от двете
    # си страни по една точка от всеки клас, затова най-доброто е w = 0 и p = 0.5 за
    # всички точки. Дървото пита за един признак наведнъж и с два въпроса разделя
    # четирите ъгъла: областите му са правоъгълници, а не полуравнини.
    # Първият въпрос сам по себе си не печели нищо: и при x1, и при x2 двата дяла са
    # по 1 към 1, т.е. Gain = 0. Той е полезен само заедно с втория. Алчният
    # алгоритъм не вижда напред, но scikit-learn пак разделя, защото възелът не е чист.
    xor = pd.DataFrame({"x1": [0, 0, 1, 1], "x2": [0, 1, 0, 1], "y": [0, 1, 1, 0]})
    X, y = xor[["x1", "x2"]], xor["y"]
    logistic = LogisticRegression(C=np.inf).fit(X, y)
    tree = DecisionTreeClassifier(criterion="entropy", random_state=0).fit(X, y)
    display(xor.assign(**{
        "P(1), логистична регресия": logistic.predict_proba(X)[:, 1].round(3),
        "клас, дърво": tree.predict(X),
    }))
    print("Точност: логистична регресия", logistic.score(X, y), "| дърво", tree.score(X, y))
    for attribute in ["x1", "x2"]:
        print(f"Gain в корена за {attribute}: {split_scores(xor, attribute, target='y')['Gain']:.3f}")
    print(export_text(tree, feature_names=["x1", "x2"]))


def to_test_3(golf):
    # RSS(T) = 1216.4. Outlook намалява RSS най-много, с 274.0, и пак е в корена,
    # както при SDR. Двата критерия обаче не дават една и съща подредба: при SDR
    # windy (0.28) е малко пред humidity (0.27), а при ΔRSS humidity (68.6) е пред
    # windy (47.1). SDR сравнява стандартни отклонения, а RSS квадрати на
    # отклоненията, затова големите отклонения тежат различно.
    hours = golf["hours"]
    rss_root = float(((hours - hours.mean()) ** 2).sum())
    s_root = float(hours.std(ddof=0))
    rows = []
    for attribute in ATTRIBUTES:
        groups = [group for _, group in golf.groupby(attribute)["hours"]]
        rss_split = sum(float(((g - g.mean()) ** 2).sum()) for g in groups)
        s_split = sum(len(g) / len(golf) * float(g.std(ddof=0)) for g in groups)
        rows.append({"атрибут": attribute, "RSS(T, X)": rss_split, "ΔRSS": rss_root - rss_split,
                     "SDR": s_root - s_split})
    print(f"RSS(T) = {rss_root:.1f}")
    display(pd.DataFrame(rows).set_index("атрибут").sort_values("ΔRSS", ascending=False).round(2))


def to_test_4(data_path=None):
    # P(free | spam) = 0.228: думата е в около всяко четвърто спам съобщение.
    # P(spam | free) = 0.742: от съобщенията с "free" почти три от четири са спам.
    # Двете вероятности са различни, защото отговарят на различни въпроси, както
    # P(облачно | дъжд) и P(дъжд | облачно). Априорната вероятност P(spam) = 0.134 е
    # малка, но "free" е 19 пъти по-честа в спама (0.228 срещу 0.012), и това е
    # достатъчно. Теоремата на Бейс дава точно делът, преброен направо.
    sms = pd.read_csv(data_path or DATA / "sms_spam.csv")
    spam = sms["label"] == "spam"
    has_free = sms["text"].str.contains(r"\bfree\b", case=False, regex=True)
    p_spam, p_free, p_free_given_spam = spam.mean(), has_free.mean(), has_free[spam].mean()
    print(f"P(spam) = {p_spam:.3f} | P(free) = {p_free:.3f} | P(free | spam) = {p_free_given_spam:.3f}"
          f" | P(free | legit) = {has_free[~spam].mean():.3f}")
    print(f"По теоремата на Бейс: P(spam | free) = {p_free_given_spam:.3f} · {p_spam:.3f} / {p_free:.3f}"
          f" = {p_free_given_spam * p_spam / p_free:.3f}")
    print(f"Преброено направо: {int((has_free & spam).sum())} спам от {int(has_free.sum())} съобщения с free"
          f" = {spam[has_free].mean():.3f}")


def to_test_5(golf):
    # Копието на humidity не носи нова информация, но наивният Бейс го брои като
    # независимо доказателство. P(High | No) / P(High | Yes) = (4/5) / (3/9) = 2.4 се
    # умножава още веднъж и P(No | x) расте от 0.795 на 0.903, а с още едно копие на
    # 0.957. Класът не се сменя, но моделът става по-уверен, отколкото данните
    # позволяват. Така се проявява наивното предположение, когато признаците
    # зависят един от друг.
    day = {"outlook": "Rainy", "temp": "Cool", "humidity": "High", "windy": True}
    data, features, rows = golf.copy(), list(ATTRIBUTES), []
    for copies in range(3):
        if copies:
            name = f"humidity_{copies + 1}"
            data[name], day[name] = data["humidity"], day["humidity"]
            features.append(name)
        scores = naive_bayes_scores(data, features, day)
        rows.append({"копия на humidity": copies, "оценка Yes": scores["Yes"], "оценка No": scores["No"],
                     "P(No | x)": scores["No"] / scores.sum()})
    display(pd.DataFrame(rows).set_index("копия на humidity").round(5))


def to_test_6(train_texts, labels):
    # 1) Редът на думите не променя нищо: моделът вижда само колко пъти се среща
    #    всяка дума (торба с думи).
    # 2) Всяко повторение умножава още веднъж по P(дума | клас). "просрочие" е 3 пъти
    #    по-вероятна в риск (3/14 срещу 1/14), затова второто ѝ срещане вдига
    #    P(риск) от 0.75 на 0.90.
    # 3) "ипотека" не е в речника и CountVectorizer я пропуска, т.е. непознатите думи
    #    не влияят.
    # 4) Без изглаждане "просрочие" има P = 0 в нормален, затова P(риск) = 1 за всеки
    #    текст с тази дума. "доход" и "плащане" пък имат P = 0 в риск. В последния
    #    текст има нули и в двата класа и резултатът зависи само от това в кой клас
    #    нулите са повече (две в риск срещу една в нормален), а не от смисъла.
    #    С α = 1 нулите изчезват и всяка дума допринася според честотата си.
    vectorizer = CountVectorizer().fit(train_texts)
    X = vectorizer.transform(train_texts)
    smooth = MultinomialNB(alpha=1.0).fit(X, labels)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        no_smoothing = MultinomialNB(alpha=1e-10).fit(X, labels)
    risk = list(smooth.classes_).index("риск")
    queries = ["клиент просрочие", "просрочие клиент", "клиент просрочие просрочие", "клиент просрочие ипотека",
               "доход плащане просрочие"]
    X_new = vectorizer.transform(queries)
    display(pd.DataFrame({
        "P(риск), α = 1": smooth.predict_proba(X_new)[:, risk],
        "P(риск), без изглаждане": no_smoothing.predict_proba(X_new)[:, risk],
    }, index=queries).round(3))


# --- Задача: спам филтър с наивен Бейс и дърво на решенията ---


def train(data_path=None):
    """SMS съобщенията: броене на думите, наивен Бейс, логистична регресия, дърво и постоянна прогноза."""
    sms = pd.read_csv(data_path or DATA / "sms_spam.csv")
    y = (sms["label"] == "spam").astype(int)
    train_texts, test_texts, y_train, y_test = train_test_split(
        sms["text"], y, test_size=0.2, random_state=42, stratify=y
    )
    vectorizer = CountVectorizer(min_df=2).fit(train_texts)
    X_train, X_test = vectorizer.transform(train_texts), vectorizer.transform(test_texts)
    naive_bayes = MultinomialNB().fit(X_train, y_train)
    logistic = LogisticRegression(max_iter=1000).fit(X_train, y_train)
    small_tree = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train, y_train)
    full_tree = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
    baseline = DummyClassifier().fit(X_train, y_train)
    return {
        "vectorizer": vectorizer, "naive_bayes": naive_bayes, "small_tree": small_tree, "full_tree": full_tree,
        "X_train": X_train, "y_train": y_train, "X_test": X_test, "y_test": y_test,
        "accuracy": {
            "постоянна прогноза": baseline.score(X_test, y_test),
            "дърво, дълбочина 3": small_tree.score(X_test, y_test),
            "пълно дърво": full_tree.score(X_test, y_test),
            "логистична регресия": logistic.score(X_test, y_test),
            "наивен Бейс": naive_bayes.score(X_test, y_test),
        },
    }


def main():
    result = train()
    vectorizer, naive_bayes = result["vectorizer"], result["naive_bayes"]
    print(f"Тренировъчни: {result['X_train'].shape[0]}, тестови: {result['X_test'].shape[0]},"
          f" думи в речника: {len(vectorizer.vocabulary_)}")
    for name, accuracy in result["accuracy"].items():
        print(f"Тестова точност, {name}: {accuracy:.4f}")

    # Отношението P(дума | spam) / P(дума | legit) казва колко пъти всяко срещане на
    # думата умножава шансовете за спам. Първите думи не се срещат нито веднъж в
    # нормалните съобщения: там P идва само от изглаждането с α = 1.
    words = vectorizer.get_feature_names_out()
    log_ratio = naive_bayes.feature_log_prob_[1] - naive_bayes.feature_log_prob_[0]
    order = np.argsort(log_ratio)
    print("\nДумите, които издават спама:")
    print(", ".join(f"{words[i]} ×{np.exp(log_ratio[i]):.0f}" for i in order[::-1][:10]))
    print("Думите, които издават нормалното съобщение:")
    print(", ".join(f"{words[i]} ×{np.exp(-log_ratio[i]):.0f}" for i in order[:10]))

    messages = ["Congratulations! You have won a FREE prize. Call now to claim",
                "Are we still meeting for lunch tomorrow?"]
    for message, p in zip(messages, naive_bayes.predict_proba(vectorizer.transform(messages))[:, 1]):
        print(f"P(спам) = {p:.6f}: {message}")

    # Наивният Бейс е генеративен модел: от P(дума | spam) могат да се теглят думи.
    # Думите са типични за спама, но без ред, защото моделът не учи словоред.
    p_spam_words = np.exp(naive_bayes.feature_log_prob_[1])
    print("\n10 думи, изтеглени от P(дума | spam):",
          " ".join(np.random.default_rng(7).choice(words, size=10, p=p_spam_words)))

    # Първият въпрос на дървото е "call". Пълното дърво запомня тренировъчните
    # съобщения почти без грешка, но на тестовите е по-слабо от наивния Бейс.
    small_tree, full_tree = result["small_tree"], result["full_tree"]
    print("\nДърво с дълбочина 3:")
    print(export_text(small_tree, feature_names=list(words)))
    for name, tree in [("дълбочина 3", small_tree), ("пълно дърво", full_tree)]:
        print(f"{name}: дълбочина {tree.get_depth()}, листа {tree.get_n_leaves()},"
              f" тренировъчна точност {tree.score(result['X_train'], result['y_train']):.4f},"
              f" тестова {tree.score(result['X_test'], result['y_test']):.4f}")


if __name__ == "__main__":
    main()
