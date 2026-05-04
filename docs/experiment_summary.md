# Experiment Summary

Короткая исследовательская выжимка из проекта по решающим деревьям и bias-variance decomposition.

## Что реализовано

- Векторизованный перебор порогов для критерия Джини.
- Классификационное дерево с поддержкой вещественных и категориальных признаков.
- Ограничения `max_depth`, `min_samples_split`, `min_samples_leaf`.
- Сравнение собственной реализации со `sklearn.tree.DecisionTreeClassifier`.
- Оценка bias/variance/error через bootstrap и out-of-bag предсказания.
- Эксперименты с bagging для линейной регрессии, дерева и случайного леса.

## Основные наблюдения

- Неограниченное дерево легко достигает высокого train quality, но его качество сильнее зависит от структуры данных и шума.
- Ограничения на глубину и размер листа дают более устойчивое поведение на test split.
- Bagging заметно снижает variance у нестабильных моделей, особенно у решающего дерева.
- Для случайного леса дополнительный bagging почти не даёт выигрыша: ансамбль уже снижает variance внутри себя.

## Ключевые результаты

На California Housing decomposition показала ожидаемую картину:

- `LinearRegression`: высокий bias, умеренный variance.
- `DecisionTreeRegressor`: низкий bias, высокий variance.
- `RandomForestRegressor`: сопоставимый bias с деревом, но намного меньший variance.
- `Bagging DecisionTreeRegressor`: резкое снижение variance по сравнению с одиночным деревом.
