import re
import os
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageStat
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(os.getcwd())
CSV_PATH = BASE_DIR / "properties.csv"
DESC_DIR = BASE_DIR / "descriptions"
IMG_DIR = BASE_DIR / "images"
FIGURES_DIR = BASE_DIR / "grafai"
RANDOM_STATE = 42
COLUMN_NAMES = [
    "reference",
    "location",
    "price_raw",
    "title",
    "bedrooms",
    "bathrooms",
    "indoor_surface_sqm",
    "outdoor_surface_sqm",
    "feature_list",
]

DROP_COLUMNS = ["reference", "plot_area_sqm", "number_of_images"]


def drop_unneeded_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=DROP_COLUMNS, errors="ignore")


TEXT_KEYWORDS = {
    "has_pool": ["pool", "piscina"],
    "has_sea_view": ["sea view", "seaview", "mar sea", "ocean view"],
    "has_garage": ["garage", "garaje", "parking"],
    "has_close_to_town": ["close to town", "near town", "walking distance to town"],
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

CONTINUOUS_FEATURES = [
    "bedrooms",
    "bathrooms",
    "indoor_surface_sqm",
    "outdoor_surface_sqm",
    "plot_area_sqm",
    "total_surface",
    "feature_count",
    "description_length",
    "number_of_images",
    "average_brightness",
    "average_contrast",
    "avg_red",
    "avg_green",
    "avg_blue",
]


MIN_TAG_FREQUENCY = 50

REQUIRED_UI_COLUMNS = [
    "location",
    "property_type",
    "bedrooms",
    "bathrooms",
    "indoor_surface_sqm",
]

RESIDENTIAL_PROPERTY = {"Villa", "House", "Townhouse", "Apartment"}

PROPERTY_TYPE_CLASSIFICATION = {
    "detached villa": "Villa",
    "villa": "Villa",
    "detached": "House",
    "semi-detached": "House",
    "house": "House",
    "town house": "Townhouse",
    "townhouse": "Townhouse",
    "apartment": "Apartment",
    "ground flat": "Apartment",
    "plot": "Plot",
    "land": "Plot",
    "cafe": "Commercial",
    "restaurant": "Commercial",
    "bar / nightclub": "Commercial",
    "bar": "Commercial",
    "shop": "Commercial",
    "warehouse": "Commercial",
    "storage": "Commercial",
    "office": "Office",
    "garage": "Parking",
    "parking": "Parking",
}

PROPERTY_TYPE_BEDROOM_PATTERN = re.compile(r"^\s*\d+\s+bedroom(?:s)?\s*", re.IGNORECASE)


def extractPropertyTypeRaw(title: str) -> str:
#property type bet jeigu bedroom su regex praclearina
    if not isinstance(title, str) or not title.strip():
        return "Other"
    cleaned = PROPERTY_TYPE_BEDROOM_PATTERN.sub("", title).strip()
    if not cleaned:
        cleaned = title.strip()
    return cleaned.title()

#:#
def mapToCanonicalPropertyType(rawType: str) -> str:
    normalized = str(rawType).strip().lower()
    if not normalized:
        return "Other"
    return PROPERTY_TYPE_CLASSIFICATION.get(normalized, "Other")


def ensureFiguresDir() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)


def plotHistogramsBeforeAfter(beforeDf: pd.DataFrame, afterDf: pd.DataFrame, columns: list[str]) -> None:
    ensureFiguresDir()
    for col in columns:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        dataBefore = beforeDf[col].dropna()
        dataAfter = afterDf[col].dropna()
        if dataBefore.empty or dataAfter.empty:
            plt.close(fig)
            continue
        bins = 30
        axes[0].hist(dataBefore, bins=bins, color="skyblue", edgecolor="black")
        axes[0].set_title("Pries valyma")
        axes[0].set_xlabel(col)
        axes[0].set_ylabel("Count")

        axes[1].hist(dataAfter, bins=bins, color="lightgreen", edgecolor="black")
        axes[1].set_title("Po Valymo")
        axes[1].set_xlabel(col)
        axes[1].set_ylabel("Count")
        fig.suptitle(f"{col} histograma pries ir po valymo")
        fig.tight_layout()
        safeCol = col.replace(" ", "_")
        fig.savefig(FIGURES_DIR / f"{safeCol.lower()}HistogramaPiresPo.png")
        plt.close(fig)


def plotBoxplotsBeforeAfter(beforeDf: pd.DataFrame, afterDf: pd.DataFrame, columns: list[str]) -> None:
    ensureFiguresDir()
    for col in columns:
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        dataBefore = beforeDf[col].dropna()
        dataAfter = afterDf[col].dropna()
        if dataBefore.empty or dataAfter.empty:
            plt.close(fig)
            continue
        axes[0].boxplot(dataBefore, vert=True)
        axes[0].set_title("Pries valyma")
        axes[0].set_ylabel(col)
        axes[1].boxplot(dataAfter, vert=True)
        axes[1].set_title("Po Valymo")
        axes[1].set_ylabel(col)

        fig.suptitle(f"{col} boxplot pries ir po IQR")
        fig.tight_layout()
        safeCol = col.replace(" ", "_")
        fig.savefig(FIGURES_DIR / f"{safeCol.lower()}BoxPlotPriesPo.png")
        plt.close(fig)


def plotCorrelationHeatmaps(beforeDf: pd.DataFrame, afterDf: pd.DataFrame, columns: list[str]) -> None:
    ensureFiguresDir()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    beforeCorr = beforeDf[columns].corr()
    afterCorr = afterDf[columns].corr()
    sns.heatmap(
        beforeCorr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        ax=axes[0],
    )
    axes[0].set_title("Koreliacija pries valyma")
    sns.heatmap(
        afterCorr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        ax=axes[1],
    )
    axes[1].set_title("Koreliacija po valymo")

    fig.suptitle("Koreliacijos palyginimas pries ir po valymo")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "CorrelationHeatMapBeforeAfter.png")
    plt.close(fig)


def normalizeFeatureTag(rawTag: str) -> str:
    cleaned = rawTag.strip().lower()
    if not cleaned:
        return ""
    return cleaned.replace(" ", "_")

#jei mazai tokiu tag dataset paskirstom i has_other_feature
def extractFeatureTags(dataFrame: pd.DataFrame, minFrequency: int = MIN_TAG_FREQUENCY) -> tuple[pd.DataFrame, list[str]]:
    tagCounter: Counter[str] = Counter()
    tagMap: dict[int, set[str]] = {}
    for idx, rawFeatures in zip(dataFrame.index, dataFrame["feature_list"].fillna("")):
        normalizedTags: set[str] = set()
        for rawTag in rawFeatures.split("|"):
            normalized = normalizeFeatureTag(rawTag)
            if normalized:
                normalizedTags.add(normalized)
        tagMap[idx] = normalizedTags
        tagCounter.update(normalizedTags)

    #Freq filtravikas palieka populiarius tags
    selectedTags = sorted([tag for tag, count in tagCounter.items() if count >= minFrequency])
    selectedSet = set(selectedTags)
    tagColumns = [f"has_{tag}" for tag in selectedTags]
    allColumns = tagColumns + ["has_other_feature"]
    tagMatrix = pd.DataFrame(0, index=dataFrame.index, columns=allColumns, dtype=int)

    for idx, tags in tagMap.items():
        for tag in tags:
            if tag in selectedSet:
                tagMatrix.at[idx, f"has_{tag}"] = 1
        if any(tag not in selectedSet for tag in tags):
            tagMatrix.at[idx, "has_other_feature"] = 1

    return tagMatrix, allColumns


def loadProperties(csvPath: Path) -> pd.DataFrame:
    dataFrame = pd.read_csv(csvPath, header=None, names=COLUMN_NAMES)
    #€1,250,000 i 1250000
    dataFrame["price_eur"] = (
        dataFrame["price_raw"]
        .astype(str)
        .str.replace("€", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    dataFrame["price_eur"] = pd.to_numeric(dataFrame["price_eur"], errors="coerce")
    numericCols = ["bedrooms", "bathrooms", "indoor_surface_sqm", "outdoor_surface_sqm"]
    #numeric
    for col in numericCols:
        dataFrame[col] = pd.to_numeric(dataFrame[col], errors="coerce")
    #lovos tulikai daugiau uz 20
    # dataFrame.loc[dataFrame["bedrooms"] > 20, "bedrooms"] = np.nan
    # dataFrame.loc[dataFrame["bathrooms"] > 20, "bathrooms"] = np.nan
    
    #Raw type ir apkarpyta type
    dataFrame["property_type_raw"] = dataFrame["title"].apply(extractPropertyTypeRaw)
    dataFrame["property_type"] = dataFrame["property_type_raw"].apply(mapToCanonicalPropertyType)

    #Plots neturi bedroom/bathroom 
    dataFrame["plot_area_sqm"] = np.nan
    plotMask = dataFrame["property_type"] == "Plot"
    dataFrame.loc[plotMask, "plot_area_sqm"] = pd.to_numeric(dataFrame.loc[plotMask, "bedrooms"], errors="coerce")
    dataFrame.loc[plotMask, ["bedrooms", "bathrooms", "indoor_surface_sqm"]] = np.nan

    #isskiriam commericail,office,parking
    nonResidentialMask = dataFrame["property_type"].isin(["Commercial", "Office", "Parking"])
    dataFrame.loc[nonResidentialMask, ["bedrooms", "bathrooms"]] = np.nan
    dataFrame["feature_list"] = dataFrame["feature_list"].fillna("")
    dataFrame["feature_count"] = [0 if x == "" else len(x.split("|")) for x in dataFrame["feature_list"]]
    # print(dataFrame.to_string())
    return dataFrame


def describeDataset(dataFrame: pd.DataFrame, numericCols: list[str], categoricalCols: list[str]) -> None:
    dataFrame.sort_index()
    print("Dataset dydis:", dataFrame.shape)
    # print()
    # print("Stulpeliu tipai:")
    # print(dataFrame.dtypes)
    print()
    print("Skaitiniai apibudinti:")
    print(dataFrame[numericCols].describe().transpose())
    print()
    print("Top kategoriniai dydziai:")
    for col in categoricalCols:
        print()
        print(f"{col} Value dydis top(5):")
        print(dataFrame[col].value_counts().head())


def extractTextFeatures(dataFrame: pd.DataFrame) -> pd.DataFrame:
    records = []
    for ref in dataFrame["reference"]:
        descPath = DESC_DIR / f"{ref}.txt"
        textLower = ""
        if descPath.exists():
            try:
                rawText = descPath.read_text(encoding="utf-8", errors="ignore")
                textLower = rawText.lower()
            except Exception:
                textLower = ""
        words = textLower.split()
        feature = {
            "reference": ref,
            "description_length": float(len(words)) if textLower else np.nan,
        }
        for featureName, keywords in TEXT_KEYWORDS.items():
            feature[featureName] = int(any(keyword in textLower for keyword in keywords)) if textLower else 0
        records.append(feature)
    return pd.DataFrame(records)


def compute_image_features_from_sources(folder_path: Path | None = None, explicit_paths: list[Path] | None = None) -> dict[str, float | int]:
    candidate_files: list[Path] = []

    if folder_path is not None:
        try:
            folder = Path(folder_path)
            if folder.exists() and folder.is_dir():
                for image_path in folder.iterdir():
                    if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                        candidate_files.append(image_path)
        except Exception:
            pass

    if explicit_paths:
        for path in explicit_paths:
            try:
                candidate = Path(path)
            except Exception:
                continue
            if candidate.exists() and candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTENSIONS:
                candidate_files.append(candidate)

    unique_files: list[Path] = []
    seen: set[Path] = set()
    for file_path in candidate_files:
        try:
            resolved = file_path.resolve()
        except Exception:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        unique_files.append(file_path)

    brightnessValues: list[float] = []
    contrastValues: list[float] = []
    redValues: list[float] = []
    greenValues: list[float] = []
    blueValues: list[float] = []
    processed_images = 0

    for image_path in unique_files:
        try:
            with Image.open(image_path) as img:
                rgbImg = img.convert("RGB")
                rgbStats = ImageStat.Stat(rgbImg)
                meanR, meanG, meanB = rgbStats.mean
                redValues.append(meanR)
                greenValues.append(meanG)
                blueValues.append(meanB)

                grayImg = rgbImg.convert("L")
                grayStats = ImageStat.Stat(grayImg)
                brightness = float(grayStats.mean[0])
                contrast = float(grayStats.stddev[0])
                brightnessValues.append(brightness)
                contrastValues.append(contrast)
            processed_images += 1
        except Exception:
            continue

    return {
        "number_of_images": processed_images,
        "average_brightness": float(np.mean(brightnessValues)) if brightnessValues else np.nan,
        "average_contrast": float(np.mean(contrastValues)) if contrastValues else np.nan,
        "avg_red": float(np.mean(redValues)) if redValues else np.nan,
        "avg_green": float(np.mean(greenValues)) if greenValues else np.nan,
        "avg_blue": float(np.mean(blueValues)) if blueValues else np.nan,
    }


def extractImageFeatures(dataFrame: pd.DataFrame) -> pd.DataFrame:
    records = []
    for ref in dataFrame["reference"]:
        folder = IMG_DIR / ref
        feature_dict = compute_image_features_from_sources(folder_path=folder)
        record = {"reference": ref}
        record.update(feature_dict)
        records.append(record)
    return pd.DataFrame(records)


def logDataQuality(dataFrame: pd.DataFrame, numericCols: list[str]) -> None:
    print()
    print("Trukstamos reiskmes pagal stulpeli:")
    print(dataFrame.isnull().sum())
    print()
    print("Outlier kiekis naudojant IQR:")
    for col in numericCols:
        seriesData = dataFrame[col].dropna()
        if seriesData.empty:
            continue
        q1 = seriesData.quantile(0.25)
        q3 = seriesData.quantile(0.75)
        iqr_value = stats.iqr(seriesData, nan_policy="omit")
        k = 1.5
        lower = q1 - k * iqr_value
        upper = q3 + k * iqr_value
        outliers = ((dataFrame[col] < lower) | (dataFrame[col] > upper)).sum()
        print(f"{col}: {outliers}")


def removeOutliersIqr(dataFrame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if not columns:
        return dataFrame.reset_index(drop=True)
    mask = pd.Series(True, index=dataFrame.index)
    for col in columns:
        seriesData = dataFrame[col].dropna()
        if seriesData.empty:
            continue
        q1 = seriesData.quantile(0.25)
        q3 = seriesData.quantile(0.75)
        iqr_value = stats.iqr(seriesData, nan_policy="omit")
        k = 1.5
        lower = q1 - k * iqr_value
        upper = q3 + k * iqr_value
        mask &= ~((dataFrame[col] < lower) | (dataFrame[col] > upper))
    removed = int((~mask).sum())
    if removed:
        print(f"Panaikino {removed} outliers is training data naudojant IQR filtrus stulpeliam: {columns}.")
    return dataFrame[mask].reset_index(drop=True)


def splitDataset(dataFrame: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    
    trainDf, tempDf = train_test_split(
        dataFrame,
        test_size=0.30,
        random_state=RANDOM_STATE,
        shuffle=True
    )

    valDf, testDf = train_test_split(
        tempDf,
        test_size=0.50,
        random_state=RANDOM_STATE,
        shuffle=True
    )

    if verbose:
        print()
        print(f"Split dydziai: train: {len(trainDf)}, val: {len(valDf)}, test: {len(testDf)}")

    return (
        trainDf.reset_index(drop=True),
        valDf.reset_index(drop=True),
        testDf.reset_index(drop=True),
    )



def computePriceCorrelations(trainDf: pd.DataFrame, continuousCols: list[str]) -> dict[str, float]:
    correlations: dict[str, float] = {}
    print()
    print("Pearsono correleacija su kaina (train set)")
    for col in continuousCols:
        if col not in trainDf:
            continue
        if trainDf[col].dropna().empty:
            continue
        corrValue = trainDf[col].corr(trainDf["price_eur"])
        if pd.isna(corrValue):
            continue
        correlations[col] = corrValue
        print(f"{col}: {corrValue:.3f}")
    print("\nProperty type distribution (train set) helps interpret these correlations qualitatively:")
    print(trainDf["property_type"].value_counts().head())
    return correlations


def encodeCategoricals(dataFrame: pd.DataFrame, categoricalCols: list[str], categoryLevels: dict[str, list[str]]) -> pd.DataFrame:
    encodedParts = []
    for col in categoricalCols:
        categories = categoryLevels.get(col, [])
        catSeries = pd.Categorical(dataFrame[col], categories=categories)
        dummies = pd.get_dummies(catSeries, prefix=col).astype(int)
        encodedParts.append(dummies)
    if encodedParts:
        return pd.concat(encodedParts, axis=1)
    return pd.DataFrame(index=dataFrame.index)


def prepareForMl(trainDf: pd.DataFrame, valDf: pd.DataFrame, testDf: pd.DataFrame, tagFeatureCols: list[str]) -> dict[str, pd.DataFrame]:
    numericCols = [
        col for col in [
            "price_eur",
            "bedrooms",
            "bathrooms",
            "indoor_surface_sqm",
            "outdoor_surface_sqm",
            "total_surface",
            "feature_count",
            "description_length",
            "number_of_images",
            "average_brightness",
            "average_contrast",
            "avg_red",
            "avg_green",
            "avg_blue",
        ]
    if col in trainDf.columns and col in valDf.columns and col in testDf.columns
]

    binaryCols = ["has_pool", "has_sea_view", "has_garage", "has_close_to_town", "has_outdoor_surface"] + tagFeatureCols
    categoricalCols = ["location", "property_type"]
    identifierCols = ["reference"]

    categoryLevels = {
        col: sorted(trainDf[col].dropna().unique().tolist())
        for col in categoricalCols
    }

    numericImputer = SimpleImputer(strategy="median")
    numericImputer.fit(trainDf[numericCols])

    def applyImputer(dataFrame: pd.DataFrame) -> pd.DataFrame:
        copyDf = dataFrame.copy()
        copyDf[numericCols] = numericImputer.transform(copyDf[numericCols])
        return copyDf

    trainImputed = applyImputer(trainDf)
    valImputed = applyImputer(valDf)
    testImputed = applyImputer(testDf)

    columnsToScale = [col for col in numericCols if col != "price_eur"]
    scaler = StandardScaler()
    scaler.fit(trainImputed[columnsToScale])

    def applyScaling(dataFrame: pd.DataFrame) -> pd.DataFrame:
        scaledDf = dataFrame.copy()
        scaledDf[columnsToScale] = scaler.transform(scaledDf[columnsToScale])
        return scaledDf

    trainScaled = applyScaling(trainImputed)
    valScaled = applyScaling(valImputed)
    testScaled = applyScaling(testImputed)

    traceCols = ["property_type_raw", "property_type"]

    def finalizeDataset(dfScaled: pd.DataFrame) -> pd.DataFrame:
        encodedDf = encodeCategoricals(dfScaled, categoricalCols, categoryLevels)
        finalDf = pd.concat(
            [
                dfScaled[identifierCols + traceCols + ["price_eur"]],
                dfScaled[[col for col in numericCols if col != "price_eur"]],
                dfScaled[binaryCols],
                encodedDf,
            ],
            axis=1,
        )
        return finalDf

    return {
        "train": finalizeDataset(trainScaled),
        "val": finalizeDataset(valScaled),
        "test": finalizeDataset(testScaled),
    }

#TESTAVIMUI
def baselineSanityCheck(trainDf: pd.DataFrame, valDf: pd.DataFrame, featureCols: list[str]) -> None:
    if not featureCols:
        print()
        print("Sanity Check")
        return
    print()
    print("Sanity Check")
    model = LinearRegression()
    model.fit(trainDf[featureCols], trainDf["price_eur"])
    valPreds = model.predict(valDf[featureCols])
    mae = float(np.mean(np.abs(valPreds - valDf["price_eur"])))
    rmse = float(np.sqrt(np.mean((valPreds - valDf["price_eur"]) ** 2)))
    print(f"Validation MAE: {mae:,.2f}")
    print(f"Validation RMSE: {rmse:,.2f}")
#TESTAVIMUI


def main() -> None:
    print("1")
    baseDf = loadProperties(CSV_PATH)
    numericOverviewCols = [
        "price_eur",
        "bedrooms",
        "bathrooms",
        "indoor_surface_sqm",
        "outdoor_surface_sqm",
        "plot_area_sqm",
    ]
    categoricalOverviewCols = ["location", "property_type"]
    print("2")
    describeDataset(baseDf, numericOverviewCols, categoricalOverviewCols)
    print("3")
    textFeatures = extractTextFeatures(baseDf)
    print("4")
    imageFeatures = extractImageFeatures(baseDf)
    dataFrame = (
        baseDf.merge(textFeatures, on="reference", how="left")
        .merge(imageFeatures, on="reference", how="left")
    )
    dataFrame["total_surface"] = dataFrame["indoor_surface_sqm"] + dataFrame["outdoor_surface_sqm"]
    #NA values kad butu NA
    dataFrame["has_outdoor_surface"] = dataFrame["outdoor_surface_sqm"].notna().astype(int)
    fullCount = len(dataFrame)
    #Residential
    residentialMask = dataFrame["property_type"].isin(RESIDENTIAL_PROPERTY)
    residentialDf = dataFrame[residentialMask].copy()
    residentialCount = len(residentialDf)
    print(f"Residential {residentialCount} is {fullCount} viso saraso (like non-residential).")

    print("5")
    #tag
    tagMatrix, tagFeatureColumns = extractFeatureTags(residentialDf)
    residentialDf = pd.concat([residentialDf, tagMatrix], axis=1)

    drop_unneeded_columns(residentialDf).to_csv(BASE_DIR / "residentialFull.csv", index=False)
    print("Saved residentialFull.csv")

    #Uirequired
    uiReadyMask = residentialDf[REQUIRED_UI_COLUMNS].notna().all(axis=1)
    uiReadyDf = residentialDf[uiReadyMask].copy()
    uiReadyCount = len(uiReadyDf)
    print(f"Eilutes Pries filtravimo: {fullCount}")
    print(f"Po residential filtravimo: {residentialCount}")
    print(f"Po UI filtravimo: {uiReadyCount}")
    

    drop_unneeded_columns(uiReadyDf).to_csv(BASE_DIR / "residentialUIReady.csv", index=False)
    print("Saved residentialUIReady.csv")

    
    statsCols = ["bedrooms", "bathrooms", "indoor_surface_sqm", "outdoor_surface_sqm"]
    print(uiReadyDf[statsCols].describe().transpose())
    ensureFiguresDir()
    for col in ["bedrooms", "bathrooms", "indoor_surface_sqm"]:
        plt.figure(figsize=(6, 4))
        uiReadyDf[col].dropna().hist(bins=30, color="skyblue", edgecolor="black")
        plt.title(f"UI-paruosta {col} histogram")
        plt.xlabel(col)
        plt.ylabel("Kiekis")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"uiParuosta{col}Hist.png")
        plt.close()
    plt.figure(figsize=(6, 4))
    uiReadyDf["property_type"].value_counts().plot(kind="bar", color="teal", edgecolor="black")
    plt.title("UI-paruosta property Kiekis")
    plt.xlabel("Property type")
    plt.ylabel("Kiekis")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "uiReadyPropertyTypeBar.png")
    plt.close()
    #Train/Val/Test
    uiTrainRaw, uiValRaw, uiTestRaw = splitDataset(uiReadyDf, verbose=False)
    print(f"UI padalinam i: train: {len(uiTrainRaw)}, val: {len(uiValRaw)}, test: {len(uiTestRaw)}")
    for splitName, splitDf in zip(
        ["train", "val", "test"],
        [uiTrainRaw, uiValRaw, uiTestRaw],
    ):
        outputPath = BASE_DIR / f"uiReady{splitName}.csv"
        drop_unneeded_columns(splitDf).to_csv(outputPath, index=False)
        print(f"Saved {outputPath} ().")

    print("\nGrafai")
    print("6")
    visualAfterDf = removeOutliersIqr(uiReadyDf, ["price_eur", "indoor_surface_sqm"])
    histColumns = ["price_eur", "indoor_surface_sqm", "bedrooms", "bathrooms"]
    print("7")
    plotHistogramsBeforeAfter(uiReadyDf, visualAfterDf, histColumns)
    print("8")
    plotBoxplotsBeforeAfter(uiReadyDf, visualAfterDf, ["price_eur", "indoor_surface_sqm"])
    print("9")
    plotCorrelationHeatmaps(uiReadyDf, visualAfterDf, histColumns)

    logDataQuality(uiReadyDf, numericOverviewCols + ["total_surface"])

    trainDf, valDf, testDf = splitDataset(uiReadyDf)
    trainDf = removeOutliersIqr(trainDf, ["price_eur", "indoor_surface_sqm"])
    correlations = computePriceCorrelations(trainDf, CONTINUOUS_FEATURES)
    keptContinuous = [col for col, corr in correlations.items() if abs(corr) >= 0.1]
    processedSplits = prepareForMl(trainDf, valDf, testDf, tagFeatureColumns)
    baselineFeatureCols = [
        col for col in keptContinuous if col in processedSplits["train"].columns and col != "price_eur"
    ]
    baselineSanityCheck(processedSplits["train"], processedSplits["val"], baselineFeatureCols)

    for splitName, splitDf in processedSplits.items():
        outputPath = BASE_DIR / f"processed_{splitName}.csv"
        drop_unneeded_columns(splitDf).to_csv(outputPath, index=False)
        print(f"Saved {outputPath}")


if __name__ == "__main__":
    main()
