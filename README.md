# Decision Trees and Bias-Variance Decomposition

Исследовательский проект по классическим решающим деревьям: визуализация разделяющих областей, собственная реализация дерева, сравнение со `sklearn` и bias-variance decomposition через bootstrap.

Цель проекта — аккуратно разобрать поведение деревьев решений и ансамблей на небольших воспроизводимых экспериментах.

## Что внутри

- `src/decision_trees_bias_variance/tree.py` — реализация `find_best_split` и `DecisionTree`.
- `notebooks/decision_trees_bias_variance.ipynb` — эксперименты с графиками, таблицами и выводами.
- `docs/experiment_summary.md` — короткая выжимка по результатам.
- `tests/test_tree.py` — smoke-тесты для базовой корректности дерева.

## Темы

- decision trees;
- Gini criterion;
- categorical feature handling;
- overfitting and tree regularization;
- bootstrap;
- bias-variance decomposition;
- bagging and random forest comparison.

## Результаты

В ноутбуке показано:

- как меняются decision boundaries у деревьев на простых 2D-датасетах;
- как `max_depth` и `min_samples_leaf` влияют на train/test accuracy;
- как выбрать информативный признак по кривым критерия Джини;
- как собственная реализация дерева ведёт себя на табличных данных;
- почему bagging особенно полезен для моделей с высоким variance.

На decomposition-эксперименте одиночное дерево даёт низкий bias, но высокий variance, а bagging резко снижает variance почти без роста bias. Это хорошо объясняет, почему ансамбли деревьев часто устойчивее одиночных моделей.

## Быстрый запуск

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src pytest
```

Для запуска ноутбука:

```bash
PYTHONPATH=src jupyter notebook notebooks/decision_trees_bias_variance.ipynb
```
