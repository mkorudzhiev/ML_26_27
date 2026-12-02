from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, f1_score, fbeta_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import LeaveOneOut, cross_val_predict, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import resample

DATA = Path(__file__).resolve().parent / "data"
THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)


def scores(y_true, y_pred, beta=None):
    """Четирите числа от матрицата и мерките от част 2 като речник."""
    tp, fn, fp, tn = confusion_matrix(y_true, y_pred, labels=[1, 0]).ravel()
    row = {"TP": tp, "FN": fn, "FP": fp, "TN": tn,
           "precision": precision_score(y_true, y_pred, zero_division=0),
           "recall": recall_score(y_true, y_pred, zero_division=0),
           "F1": f1_score(y_true, y_pred, zero_division=0)}
    if beta is not None:
        row[f"F{beta:g}"] = fbeta_score(y_true, y_pred, beta=beta, zero_division=0)
    return row


def to_test_1():
    # Първият модел казва "yes" за всички: открива и 300-те болни (recall = 1), но
    # от 10 000 отбелязани само 300 са болни (precision = 0.03). Вторият казва "yes"
    # само веднъж и познава (precision = 1), но открива 1 от 300 болни
    # (recall = 0.0033). Accuracy на втория е 0.97, почти колкото на истинския
    # модел от точка 4 (0.965), а той е безполезен.
    # Обикновеното средно дава около 0.5 и на двата модела, все едно са наполовина
    # добри. Хармоничното средно е близо до по-малкото от двете числа: F1 е 0.058 и
    # 0.0066. Затова F1 е голямо само когато и precision, и recall са големи.
    models = {
        '"yes" за всички': {"TP": 300, "FN": 0, "FP": 9700, "TN": 0},
        '"yes" за един болен': {"TP": 1, "FN": 299, "FP": 0, "TN": 9700},
    }
    rows = {}
    for name, m in models.items():
        precision = m["TP"] / (m["TP"] + m["FP"])
        recall = m["TP"] / (m["TP"] + m["FN"])
        rows[name] = {**m, "accuracy": (m["TP"] + m["TN"]) / 10000, "precision": precision, "recall": recall,
                      "F1": 2 * precision * recall / (precision + recall), "(P + R) / 2": (precision + recall) / 2}
    display(pd.DataFrame.from_dict(rows, orient="index").round(4))


def to_test_2(model, X_val, y_val, X_test, y_test, cost_fn=5):
    # Цената е 5 · FN + FP. При праг 0.5 моделът пропуска много неплатили и цената
    # е най-голяма. Прагът с най-малка цена върху валидационните клиенти е 0.12,
    # много по-нисък от прага с най-голям F1 (0.35), защото пропуснатият неплатил
    # струва пет пъти повече. Върху тестовите клиенти изборът също е по-евтин от 0.5.
    # Ако вероятностите на модела са верни, клиентът се отбелязва, когато
    # 5 · p > 1 - p, т.е. p > 1 / (1 + 5) = 0.167. Избраният праг е близо до това
    # число. Разликата идва от шума: неплатилите във валидационните данни са само 67.
    p_val, p_test = model.predict_proba(X_val)[:, 1], model.predict_proba(X_test)[:, 1]

    def cost(y, p, t):
        predicted = p >= t
        return int(cost_fn * ((~predicted) & (y == 1)).sum() + (predicted & (y == 0)).sum())

    y_val, y_test = np.asarray(y_val), np.asarray(y_test)
    best_cost = THRESHOLDS[int(np.argmin([cost(y_val, p_val, t) for t in THRESHOLDS]))]
    best_f1 = THRESHOLDS[int(np.argmax([f1_score(y_val, (p_val >= t).astype(int)) for t in THRESHOLDS]))]
    rows = {}
    for name, t in [("праг 0.5", 0.5), ("най-голям F1", best_f1), ("най-малка цена", best_cost),
                    (f"1 / (1 + {cost_fn})", 1 / (1 + cost_fn))]:
        rows[name] = {"праг": t, "цена, валидационни": cost(y_val, p_val, t),
                      "цена, тестови": cost(y_test, p_test, t)}
    display(pd.DataFrame.from_dict(rows, orient="index").round(3))


def to_test_3(roc_example, y_val, p_val):
    # Във всяка двойка (положителен, отрицателен) се гледа кой има по-голяма
    # вероятност. При 10-те примера положителният е по-високо в 19 от 25 двойки,
    # т.е. 0.76, колкото е площта под ROC кривата. При валидационните клиенти
    # двойките са 67 · 1933 = 129 511 и делът пак съвпада с AUC = 0.959.
    # Затова AUC мери само подредбата: колко често моделът дава на положителния
    # пример по-голяма вероятност. Прагът не участва.
    def pairs_share(positive, negative):
        positive, negative = np.asarray(positive)[:, None], np.asarray(negative)[None, :]
        return (positive > negative).mean() + 0.5 * (positive == negative).mean(), positive.size * negative.size

    y_example = (roc_example["class"] == "P").astype(int)
    for name, y, p in [("10-те примера", y_example, roc_example["prob"]), ("валидационните клиенти", y_val, p_val)]:
        y, p = np.asarray(y), np.asarray(p)
        share, count = pairs_share(p[y == 1], p[y == 0])
        print(f"{name}: {count} двойки, положителният е по-високо в {share * count:.0f},"
              f" дял {share:.4f}, roc_auc_score {roc_auc_score(y, p):.4f}")


def to_test_4():
    # Без класа "измама" accuracy пада само от 0.88 на 0.87, а weighted F1 от 0.875 на
    # 0.849: измамите са 5 от 100 и в двете мерки тежат малко. Macro F1 пада от 0.697
    # на 0.540, защото F1 на измамите става 0 и влиза в средното с тежест 1/3.
    # Weighted F1 крие слабото представяне върху малкия клас, а macro F1 го показва.
    classes = ["нормално", "съмнително", "измама"]
    before = np.array([[76, 3, 1], [4, 10, 1], [3, 0, 2]])
    after = np.array([[76, 4, 0], [4, 11, 0], [3, 2, 0]])  # колоната "измама" се добавя към "съмнително"
    rows = {}
    for name, matrix in [("преди", before), ("без измама", after)]:
        y_true = np.repeat(np.repeat(classes, 3), matrix.ravel())
        y_pred = np.repeat(np.tile(classes, 3), matrix.ravel())
        rows[name] = {"accuracy": (y_true == y_pred).mean(),
                      "macro F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
                      "weighted F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
                      "F1 на измамите": f1_score(y_true, y_pred, labels=["измама"], average="macro",
                                                 zero_division=0)}
    display(pd.DataFrame.from_dict(rows, orient="index").round(3))


def to_test_5(default_data, features, X_train, y_train, X_val, y_val):
    # При oversampling преди разделянето всеки неплатил клиент има средно 29 копия и
    # почти всички попадат и в обучаващата, и в тестовата част. Дървото без
    # ограничение запомня обучаващите клиенти, затова "познава" копията в теста:
    # F1 е 0.987. Това не е обобщаване, а изтичане на данни (data leakage).
    # Правилно е oversampling само на обучаващите клиенти и оценка с истинските
    # валидационни. Тогава F1 на същото дърво е 0.304.
    # Правилото е същото като за теглата: всичко, което се учи от данните, се учи
    # само от обучаващото множество.
    minority = default_data[default_data["default"] == 1]
    majority = default_data[default_data["default"] == 0]
    leaky = pd.concat([majority, resample(minority, replace=True, n_samples=len(majority), random_state=0)])
    X_a, X_b, y_a, y_b = train_test_split(leaky[features], leaky["default"], test_size=0.2, random_state=0,
                                          stratify=leaky["default"])
    leaky_tree = DecisionTreeClassifier(random_state=0).fit(X_a, y_a)

    train = X_train.assign(default=y_train)
    rare, common = train[train["default"] == 1], train[train["default"] == 0]
    over = pd.concat([common, resample(rare, replace=True, n_samples=len(common), random_state=0)])
    proper_tree = DecisionTreeClassifier(random_state=0).fit(over[features], over["default"])

    rows = {
        "oversampling преди разделянето": scores(y_b, leaky_tree.predict(X_b)),
        "oversampling само на обучаващите": scores(y_val, proper_tree.predict(X_val)),
    }
    display(pd.DataFrame.from_dict(rows, orient="index").round(3))


def to_test_6(data_path=None):
    # Върху обучаващите данни дървото познава и 24-те пациенти. С leave-one-out
    # всеки пациент се предсказва от дърво, което не го е виждало, и се познават 20
    # от 24, т.е. 0.833. Сгрешени са двама пациенти с "none", един със "soft" и един с
    # "hard". Macro F1 е 0.806.
    # При 24 примера обикновеното разделяне 80/20 би оставило 5 пациенти за тест и
    # оценката би зависела много от това кои са. Leave-one-out използва всеки пациент
    # и за тест, а обученията са само 24.
    lenses = pd.read_csv(data_path or DATA / "lenses.csv")
    X = pd.get_dummies(lenses.drop(columns="lenses"), dtype=int)
    y = lenses["lenses"]
    tree = DecisionTreeClassifier(criterion="entropy", random_state=0)
    predicted = cross_val_predict(tree, X, y, cv=LeaveOneOut())
    print("Точност върху обучаващите данни:", tree.fit(X, y).score(X, y))
    print("Познати с leave-one-out:", int((predicted == y).sum()), "от", len(y))
    order = ["none", "soft", "hard"]
    display(pd.DataFrame(confusion_matrix(y, predicted, labels=order),
                         index=[f"верен {c}" for c in order], columns=[f"предсказан {c}" for c in order]))
    print(classification_report(y, predicted, labels=order, digits=3))


# --- Задача: оценка на спам филтъра ---


def train(data_path=None):
    """SMS съобщенията: разделяне 60/20/20, броене на думите, наивен Бейс и логистична регресия."""
    sms = pd.read_csv(data_path or DATA / "sms_spam.csv")
    y = (sms["label"] == "spam").astype(int)
    train_texts, rest_texts, y_train, y_rest = train_test_split(
        sms["text"], y, test_size=0.4, random_state=42, stratify=y
    )
    val_texts, test_texts, y_val, y_test = train_test_split(
        rest_texts, y_rest, test_size=0.5, random_state=42, stratify=y_rest
    )
    vectorizer = CountVectorizer(min_df=2).fit(train_texts)
    X_train, X_val, X_test = (vectorizer.transform(t) for t in (train_texts, val_texts, test_texts))
    models = {
        "наивен Бейс": MultinomialNB().fit(X_train, y_train),
        "логистична регресия": LogisticRegression(max_iter=1000).fit(X_train, y_train),
    }
    return {"models": models, "X_val": X_val, "y_val": y_val, "X_test": X_test, "y_test": y_test,
            "sizes": (len(y_train), len(y_val), len(y_test))}


def main():
    result = train()
    models, X_val, y_val = result["models"], result["X_val"], result["y_val"]
    print("Обучаващи, валидационни, тестови:", result["sizes"])

    # 2. При спам филтъра FP е нормално съобщение, отбелязано като спам. То може да
    # се загуби, затова precision е по-важна от recall и мярката е F0.5.
    # Логистичната регресия има по-голяма precision (2 FP срещу 5) и по-голям F0.5,
    # а наивният Бейс по-голям recall и F1.
    rows = {name: scores(y_val, model.predict(X_val), beta=0.5) for name, model in models.items()}
    print("\nВалидационни съобщения, праг 0.5:")
    print(pd.DataFrame.from_dict(rows, orient="index").round(4).to_string())

    # 3. AUC: 0.987 за логистичната регресия и 0.978 за наивния Бейс. Логистичната
    # регресия подрежда съобщенията по-добре при всички прагове.
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, model in models.items():
        p = model.predict_proba(X_val)[:, 1]
        fpr, tpr, _ = roc_curve(y_val, p)
        ax.plot(fpr, tpr, label=f"{name}, AUC = {roc_auc_score(y_val, p):.3f}")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", label="случайно")
    ax.set(xlabel="FPR = FP / N", ylabel="TPR = TP / P", title="ROC криви на валидационните съобщения")
    ax.legend(loc="lower right")
    plt.show()

    # 4. Наивният Бейс е прекалено уверен: много вероятности са близо до 0 или 1.
    # Прагът с най-голям F0.5 върху валидационните съобщения е 0.92. Върху тестовите
    # той намалява нормалните съобщения в спама от 8 на 4 за сметка на 4 пропуснати
    # спам съобщения повече, а F0.5 расте от 0.933 на 0.947.
    naive_bayes = models["наивен Бейс"]
    p_val = naive_bayes.predict_proba(X_val)[:, 1]
    f_half = [fbeta_score(y_val, (p_val >= t).astype(int), beta=0.5) for t in THRESHOLDS]
    best = THRESHOLDS[int(np.argmax(f_half))]
    print(f"\nПраг с най-голям F0.5 върху валидационните съобщения: {best} (F0.5 = {max(f_half):.4f})")
    p_test = naive_bayes.predict_proba(result["X_test"])[:, 1]
    rows = {f"праг {t}": scores(result["y_test"], (p_test >= t).astype(int), beta=0.5) for t in (0.5, best)}
    print("Тестови съобщения, наивен Бейс:")
    print(pd.DataFrame.from_dict(rows, orient="index").round(4).to_string())


if __name__ == "__main__":
    main()
