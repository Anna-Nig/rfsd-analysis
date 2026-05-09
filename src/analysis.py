"""
Анализ датасета RFSD (Russian Financial Statements Database).

Скрипт:
1. Через streaming (pyarrow + HTTP-range) читает только нужные колонки
   и только первые row group(s) parquet-файла за 2023 год.
2. Сокращает данные до 1000 строк и 20 колонок.
3. Считает описательную статистику.
4. Строит гистограммы по 3 колонкам и анализирует выбросы.
5. Считает и визуализирует матрицу корреляции по 20 колонкам.
6. Строит scatter plot для пары наиболее коррелирующих колонок.
7. Сохраняет графики в figures/, описательную статистику в data/.
"""

from __future__ import annotations

import os
from pathlib import Path

import fsspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import seaborn as sns

# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
FIG_DIR = PROJECT_ROOT / "figures"
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

DATASET_URL = (
    "https://huggingface.co/datasets/irlspbru/RFSD/resolve/main/"
    "RFSD/year=2023/part-0.parquet"
)

# 20 колонок. 4 категорийных + 16 финансовых показателей.
SELECTED_COLUMNS = [
    # Идентификаторы и метаданные
    "region",            # код региона РФ
    "okved_section",     # ОКВЭД (отрасль)
    "age",               # возраст компании, лет
    "imputed",           # флаг «здесь был пропуск»
    # Бухгалтерский баланс — активы
    "line_1100",         # внеоборотные активы
    "line_1150",         # основные средства
    "line_1200",         # оборотные активы
    "line_1210",         # запасы
    "line_1230",         # дебиторская задолженность
    "line_1250",         # денежные средства
    "line_1600",         # БАЛАНС (всего активов)
    # Бухгалтерский баланс — пассивы
    "line_1300",         # капитал и резервы
    "line_1400",         # долгосрочные обязательства
    "line_1500",         # краткосрочные обязательства
    "line_1520",         # кредиторская задолженность
    # Отчёт о финансовых результатах
    "line_2110",         # выручка
    "line_2120",         # себестоимость продаж (отрицательная)
    "line_2200",         # прибыль (убыток) от продаж
    "line_2330",         # проценты к уплате (отрицательная)
    "line_2400",         # чистая прибыль (убыток)
]

# Имена для графиков и таблиц
RENAME_MAP = {
    "line_1100": "Внеоборотные активы",
    "line_1150": "Основные средства",
    "line_1200": "Оборотные активы",
    "line_1210": "Запасы",
    "line_1230": "Дебиторская задолженность",
    "line_1250": "Денежные средства",
    "line_1600": "Баланс (всего активов)",
    "line_1300": "Капитал и резервы",
    "line_1400": "Долгосрочные обязательства",
    "line_1500": "Краткосрочные обязательства",
    "line_1520": "Кредиторская задолженность",
    "line_2110": "Выручка",
    "line_2120": "Себестоимость",
    "line_2200": "Прибыль от продаж",
    "line_2330": "Проценты к уплате",
    "line_2400": "Чистая прибыль",
    "region": "Регион",
    "okved_section": "Отрасль (ОКВЭД)",
    "age": "Возраст компании, лет",
    "imputed": "Здесь был пропуск",
}

N_ROWS = 1000
RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# 1. Streaming-загрузка
# ---------------------------------------------------------------------------

def load_sample() -> pd.DataFrame:
    """Читает только нужные колонки и достаточное число row groups,
    чтобы получить 1000 непустых строк, не скачивая весь файл."""
    print(f"Открываю parquet через HTTP range: {DATASET_URL}")
    with fsspec.open(DATASET_URL, "rb") as f:
        pf = pq.ParquetFile(f)
        print(f"Всего в файле: {pf.metadata.num_rows:,} строк, "
              f"{pf.metadata.num_columns} колонок, "
              f"{pf.metadata.num_row_groups} row groups.")

        chunks: list[pd.DataFrame] = []
        collected = 0
        # Внутри файла row groups упорядочены по региону (алфавит).
        # Чтобы выборка не оказалась моно-региональной, берём row groups
        # из равномерно распределённых позиций по всему файлу.
        n_rg = pf.metadata.num_row_groups
        target = N_ROWS * 3
        # 30 точек, равномерно от 0 до n_rg-1
        rg_indices = np.linspace(0, n_rg - 1, num=30, dtype=int).tolist()
        for rg_idx in rg_indices:
            tbl = pf.read_row_group(int(rg_idx), columns=SELECTED_COLUMNS)
            df_chunk = tbl.to_pandas()
            chunks.append(df_chunk)
            collected += len(df_chunk)
            print(f"  row group {rg_idx}: +{len(df_chunk)} строк "
                  f"(итого {collected})")
            if collected >= target:
                break

    df = pd.concat(chunks, ignore_index=True)
    # Случайная выборка ровно N_ROWS строк, чтобы избежать смещения.
    df = df.sample(n=N_ROWS, random_state=RANDOM_SEED).reset_index(drop=True)
    print(f"Итоговая выборка: {df.shape[0]} строк × {df.shape[1]} колонок.")
    return df


# ---------------------------------------------------------------------------
# 2. Описательная статистика
# ---------------------------------------------------------------------------

def describe(df: pd.DataFrame) -> pd.DataFrame:
    """Описательная статистика по числовым колонкам + категориальные."""
    num_desc = df.select_dtypes(include=[np.number]).describe().T
    num_desc["missing"] = df.select_dtypes(include=[np.number]).isna().sum()
    num_desc["dtype"] = df.select_dtypes(include=[np.number]).dtypes.astype(str)
    num_desc.to_csv(DATA_DIR / "describe_numeric.csv", encoding="utf-8")

    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    if cat_cols:
        cat_desc = df[cat_cols].describe().T
        cat_desc.to_csv(DATA_DIR / "describe_categorical.csv", encoding="utf-8")
        print("\nКатегориальные:")
        print(cat_desc)

    print("\nЧисловые (фрагмент):")
    print(num_desc[["count", "mean", "std", "min", "50%", "max", "missing"]]
          .round(2).head(20))
    return num_desc


# ---------------------------------------------------------------------------
# 3. Гистограммы и анализ выбросов
# ---------------------------------------------------------------------------

def plot_histograms(df: pd.DataFrame, columns: list[str]) -> None:
    """Гистограммы для трёх содержательных колонок + лог-шкала."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(len(columns), 2, figsize=(13, 4 * len(columns)))

    summary_rows = []
    for i, col in enumerate(columns):
        s = df[col].dropna()
        # Левая колонка — обычная гистограмма
        sns.histplot(s, bins=50, ax=axes[i, 0], color="#3b82f6")
        axes[i, 0].set_title(f"{RENAME_MAP.get(col, col)} — линейная шкала")
        axes[i, 0].set_xlabel(RENAME_MAP.get(col, col))
        axes[i, 0].set_ylabel("Число компаний")

        # Правая колонка — symlog (или log по |x|+1), чтобы хвосты были видны
        s_signed_log = np.sign(s) * np.log10(np.abs(s) + 1)
        sns.histplot(s_signed_log, bins=50, ax=axes[i, 1], color="#10b981")
        axes[i, 1].set_title(
            f"{RENAME_MAP.get(col, col)} — sign·log10(|x|+1)")
        axes[i, 1].set_xlabel("sign·log10(|x|+1)")
        axes[i, 1].set_ylabel("Число компаний")

        # IQR-выбросы
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = ((s < low) | (s > high)).sum()
        summary_rows.append({
            "column": col,
            "n": len(s),
            "min": s.min(),
            "max": s.max(),
            "mean": s.mean(),
            "median": s.median(),
            "q1": q1,
            "q3": q3,
            "iqr_lower_bound": low,
            "iqr_upper_bound": high,
            "iqr_outliers": int(outliers),
            "share_outliers_%": round(100 * outliers / len(s), 2),
        })

    plt.tight_layout()
    out_path = FIG_DIR / "histograms.png"
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Сохранил гистограммы: {out_path}")

    pd.DataFrame(summary_rows).to_csv(
        DATA_DIR / "outliers_summary.csv", index=False, encoding="utf-8")
    print("\nВыбросы (IQR×1.5):")
    print(pd.DataFrame(summary_rows)[
        ["column", "median", "iqr_outliers", "share_outliers_%", "max"]])


# ---------------------------------------------------------------------------
# 4. Матрица корреляции
# ---------------------------------------------------------------------------

def plot_corr(df: pd.DataFrame) -> pd.DataFrame:
    num = df.select_dtypes(include=[np.number]).copy()
    # Переименовываем для heatmap
    num = num.rename(columns=RENAME_MAP)
    corr = num.corr(method="pearson")
    corr.to_csv(DATA_DIR / "correlation_matrix.csv", encoding="utf-8")

    plt.figure(figsize=(13, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1, vmax=1,
        square=True,
        annot_kws={"size": 7},
        cbar_kws={"shrink": 0.8, "label": "Pearson r"},
    )
    plt.title("Матрица корреляции — 20 колонок RFSD (год 2023, n=1000)",
              fontsize=13, pad=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    out_path = FIG_DIR / "correlation_heatmap.png"
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Сохранил heatmap: {out_path}")
    return corr


def top_corr_pairs(corr: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Возвращает топ N пар колонок по абсолютной корреляции (без диагонали)."""
    c = corr.copy().astype(float)
    arr = c.values.copy()
    np.fill_diagonal(arr, np.nan)
    c = pd.DataFrame(arr, index=c.index, columns=c.columns)
    pairs = (
        c.where(np.triu(np.ones(c.shape), k=1).astype(bool))
         .stack()
         .reset_index()
    )
    pairs.columns = ["col_a", "col_b", "r"]
    pairs["abs_r"] = pairs["r"].abs()
    pairs = pairs.sort_values("abs_r", ascending=False).head(top_n)
    pairs.to_csv(DATA_DIR / "top_correlations.csv",
                 index=False, encoding="utf-8")
    print("\nТоп пар по |r|:")
    print(pairs.round(3).to_string(index=False))
    return pairs


# ---------------------------------------------------------------------------
# 5. Scatter plot для коррелирующих колонок
# ---------------------------------------------------------------------------

def plot_scatter(df: pd.DataFrame, col_x: str, col_y: str) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    sub = df[[col_x, col_y]].dropna()
    sns.scatterplot(data=sub, x=col_x, y=col_y,
                    ax=axes[0], alpha=0.5, color="#6366f1")
    axes[0].set_title(
        f"{RENAME_MAP.get(col_x, col_x)} vs {RENAME_MAP.get(col_y, col_y)}\n"
        f"(линейная шкала)")
    axes[0].set_xlabel(RENAME_MAP.get(col_x, col_x))
    axes[0].set_ylabel(RENAME_MAP.get(col_y, col_y))

    # Лог-шкала — позволяет увидеть массу мелких компаний
    sub_log = pd.DataFrame({
        col_x: np.sign(sub[col_x]) * np.log10(np.abs(sub[col_x]) + 1),
        col_y: np.sign(sub[col_y]) * np.log10(np.abs(sub[col_y]) + 1),
    })
    sns.scatterplot(data=sub_log, x=col_x, y=col_y,
                    ax=axes[1], alpha=0.5, color="#ef4444")
    sns.regplot(data=sub_log, x=col_x, y=col_y, ax=axes[1],
                scatter=False, color="black", line_kws={"lw": 1.2})
    r = sub.corr().iloc[0, 1]
    axes[1].set_title(
        f"{RENAME_MAP.get(col_x, col_x)} vs {RENAME_MAP.get(col_y, col_y)}\n"
        f"sign·log10(|x|+1), Pearson r (на исходных) = {r:.3f}")
    axes[1].set_xlabel(f"sign·log10(|{RENAME_MAP.get(col_x, col_x)}|+1)")
    axes[1].set_ylabel(f"sign·log10(|{RENAME_MAP.get(col_y, col_y)}|+1)")

    plt.tight_layout()
    out_path = FIG_DIR / "scatter_correlated.png"
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Сохранил scatter: {out_path}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    df = load_sample()

    # Сохраняем сокращённую выборку (1000×20) 
    out_csv = DATA_DIR / "rfsd_2023_sample_1000x20.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"Выборка сохранена: {out_csv}")

    print("\n" + "=" * 60)
    print("1. ОПИСАТЕЛЬНАЯ СТАТИСТИКА")
    print("=" * 60)
    describe(df)

    print("\n" + "=" * 60)
    print("2. ГИСТОГРАММЫ И ВЫБРОСЫ")
    print("=" * 60)
    hist_cols = ["age", "line_2110", "line_2400"]
    plot_histograms(df, hist_cols)

    print("\n" + "=" * 60)
    print("3. МАТРИЦА КОРРЕЛЯЦИИ")
    print("=" * 60)
    corr = plot_corr(df)
    pairs = top_corr_pairs(corr, top_n=10)

    print("\n" + "=" * 60)
    print("4. SCATTER PLOT для самой коррелирующей пары")
    print("=" * 60)
    # Для scatter удобнее работать с исходными именами line_*
    inv_map = {v: k for k, v in RENAME_MAP.items()}
    a_pretty, b_pretty = pairs.iloc[0]["col_a"], pairs.iloc[0]["col_b"]
    a = inv_map.get(a_pretty, a_pretty)
    b = inv_map.get(b_pretty, b_pretty)
    plot_scatter(df, a, b)

    print("\nГотово. Все артефакты — в data/ и figures/.")


if __name__ == "__main__":
    main()
