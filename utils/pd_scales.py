import pandas as pd
import numpy as np
from tqdm import tqdm

from utils.pd import filter_timepoint


def compute_score(row, cols):
    return sum([row[col] for col in cols])


def compute_TD_PIGD(data_df):

    # tremor dominant (TD) and postural instability and gait difficulty (PIGD)
    results_df = pd.DataFrame(data_df["PATNO"].unique(), columns=["PATNO"])

    tremor_columns = ["NP2TRMR", "NP3PTRMR", "NP3PTRML", "NP3KTRMR", "NP3KTRML", "NP3RTARU", "NP3RTALU", "NP3RTARL", "NP3RTALL", "NP3RTALJ", "NP3RTCON"]
    pigd_columns = ["NP2WALK", "NP2FREZ", "NP3GAIT", "NP3FRZGT", "NP3PSTBL"]

    if all(col in data_df.columns for col in tremor_columns):
        results_df["TD-Score"] = data_df.apply(compute_score, cols=tremor_columns, axis=1)
    if all(col in data_df.columns for col in pigd_columns):
        results_df["PIGD-Score"] = data_df.apply(compute_score, cols=pigd_columns, axis=1)
    if all(col in results_df.columns for col in ["TD-Score", "PIGD-Score"]):
        results_df["TD-PIGD"] = results_df.apply(
            lambda row: (
                "Indeterminate"
                if row["PIGD-Score"] == 0 and row["TD-Score"] == 0
                else (
                    "TD"
                    if row["PIGD-Score"] == 0 and row["TD-Score"] > 0
                    else (
                        "TD"
                        if row["PIGD-Score"] != 0 and row["TD-Score"] / row["PIGD-Score"] >= 1.15
                        else "PIGD" if row["PIGD-Score"] != 0 and row["TD-Score"] / row["PIGD-Score"] <= 0.9 else "Indeterminate" if 0.9 < row["TD-Score"] / row["PIGD-Score"] < 1.15 else np.nan
                    )
                )
            ),
            axis=1,
        )
        results_df["TD-PIGD"] = results_df["TD-PIGD"].apply(lambda x: 1 if x == "TD" else 0 if x == "PIGD" else 0.5 if x == "Indeterminate" else np.nan)

    return results_df


def compute_motor_assessments(data_df):

    results_df = pd.DataFrame(data_df["PATNO"].unique(), columns=["PATNO"])

    # Motor Assessments: MDS-UPDRS Parts I-IV
    # Part I Score
    part_i_columns = ["NP1COG", "NP1HALL", "NP1DPRS", "NP1ANXS", "NP1APAT", "NP1DDS", "NP1SLPN", "NP1SLPD", "NP1PAIN", "NP1URIN", "NP1CNST", "NP1LTHD", "NP1FATG"]
    # check if columns are in data_df
    if all(col in data_df.columns for col in part_i_columns):
        results_df["UPDRS-I-Score"] = data_df.apply(compute_score, cols=part_i_columns, axis=1)

    # Part II Score
    part_ii_columns = ["NP2SPCH", "NP2SALV", "NP2SWAL", "NP2EAT", "NP2DRES", "NP2HYGN", "NP2HWRT", "NP2HOBB", "NP2TURN", "NP2TRMR", "NP2RISE", "NP2WALK", "NP2FREZ"]
    # check if columns are in data_df
    if all(col in data_df.columns for col in part_ii_columns):
        results_df["UPDRS-II-Score"] = data_df.apply(compute_score, cols=part_ii_columns, axis=1)

    # Part III Score
    part_iii_columns = [
        "NP3SPCH",
        "NP3FACXP",
        "NP3RIGN",
        "NP3RIGRU",
        "NP3RIGLU",
        "NP3RIGRL",
        "NP3RIGLL",
        "NP3FTAPR",
        "NP3FTAPL",
        "NP3HMOVR",
        "NP3HMOVL",
        "NP3PRSPR",
        "NP3PRSPL",
        "NP3TTAPR",
        "NP3TTAPL",
        "NP3LGAGR",
        "NP3LGAGL",
        "NP3RISNG",
        "NP3GAIT",
        "NP3FRZGT",
        "NP3PSTBL",
        "NP3POSTR",
        "NP3BRADY",
        "NP3PTRMR",
        "NP3PTRML",
        "NP3KTRMR",
        "NP3KTRML",
        "NP3RTARU",
        "NP3RTALU",
        "NP3RTARL",
        "NP3RTALL",
        "NP3RTALJ",
        "NP3RTCON",
    ]
    # check if columns are in data_df
    if all(col in data_df.columns for col in part_iii_columns):
        results_df["UPDRS-III-Score"] = data_df.apply(compute_score, cols=part_iii_columns, axis=1)

    # Part IV Score
    part_iv_columns = ["NP4WDYSK", "NP4DYSKI", "NP4OFF", "NP4FLCTI", "NP4FLCTX", "NP4DYSTN"]
    # check if columns are in data_df
    if all(col in data_df.columns for col in part_iv_columns):
        results_df["UPDRS-IV-Score"] = data_df.apply(compute_score, cols=part_iv_columns, axis=1)

    # TOTAL SCORE (parts I, II and III)
    # check if columns are in results_df
    if all(col in results_df.columns for col in ["UPDRS-I-Score", "UPDRS-II-Score", "UPDRS-III-Score"]):
        results_df["UPDRS-Total-Score"] = results_df.apply(compute_score, cols=["UPDRS-I-Score", "UPDRS-II-Score", "UPDRS-III-Score"], axis=1)

    return results_df


def compute_non_motor_assessments(data_df, education_path=None, demographics_path=None):
    # Non-Motor Assessments

    results_df = pd.DataFrame(data_df["PATNO"].unique(), columns=["PATNO"])

    # Epworth Sleepiness Scale - ESS
    epworth_columns = ["ESS1", "ESS2", "ESS3", "ESS4", "ESS5", "ESS6", "ESS7", "ESS8"]
    # check if columns are in data_df
    if all(col in data_df.columns for col in epworth_columns):
        results_df["ESS-Score"] = data_df.apply(compute_score, cols=epworth_columns, axis=1)
        # ESS Score < 10: Not Sleepy, ESS Score >= 10: Sleepy
        # 1: Sleepy; 0: Not Sleepy
        results_df["ESS-Sleepiness"] = results_df["ESS-Score"].apply(lambda x: 0 if x < 10 else 1 if x >= 10 else np.nan)

    # Geriatric Depression Scale - GDS
    gds_negative_columns = ["GDSSATIS", "GDSGSPIR", "GDSHAPPY", "GDSALIVE", "GDSENRGY"]
    gds_positive_columns = ["GDSDROPD", "GDSEMPTY", "GDSBORED", "GDSAFRAD", "GDSHLPLS", "GDSHOME", "GDSMEMRY", "GDSWRTLS", "GDSHOPLS", "GDSBETER"]
    # check if columns are in data_df
    if all(col in data_df.columns for col in gds_negative_columns + gds_positive_columns):
        results_df["GDS-Score"] = data_df[gds_negative_columns + gds_positive_columns].apply(lambda x: np.nan if x.isna().any() else (x[gds_negative_columns] == 0).sum() + (x[gds_positive_columns] == 1).sum(), axis=1)
        # GDS Score < 5: Not Depressed, GDS Score >= 5: Depressed, np.nan: Missing
        # 1: Depressed; 0: Not Depressed
        results_df["GDS-Depression"] = results_df["GDS-Score"].apply(lambda x: 1 if x >= 5 else 0 if x < 5 else np.nan)

    # MoCA
    moca_columns = [
        "MCAALTTM",
        "MCACUBE",
        "MCACLCKC",
        "MCACLCKN",
        "MCACLCKH",
        "MCALION",
        "MCARHINO",
        "MCACAMEL",
        "MCAFDS",
        "MCABDS",
        "MCAVIGIL",
        "MCASER7",
        "MCASNTNC",
        "MCAVF",
        "MCAABSTR",
        "MCAREC1",
        "MCAREC2",
        "MCAREC3",
        "MCAREC4",
        "MCAREC5",
        "MCADATE",
        "MCAMONTH",
        "MCAYR",
        "MCADAY",
        "MCAPLACE",
        "MCACITY",
    ]
    # check if columns are in data_df
    if all(col in data_df.columns for col in moca_columns):
        # sum
        results_df["MOCA-Unadjusted"] = data_df.apply(compute_score, cols=moca_columns, axis=1)
        if not education_path:
            raise ValueError(
                "education_path is required to compute the adjusted MoCA score. "
                "Pass the path to your Socio-Economics CSV as education_path."
            )
        education = pd.read_csv(education_path)
        education = education[education["EVENT_ID"] == "SC"]
        # for patients that have PATNO in education, get the EDUCYRS
        results_df = pd.merge(results_df, education[["PATNO", "EDUCYRS"]], on="PATNO", how="left")

        results_df["MOCA-Score"] = results_df.apply(lambda row: row["MOCA-Unadjusted"] + 1 if row["EDUCYRS"] <= 12 and row["MOCA-Unadjusted"] < 30 else row["MOCA-Unadjusted"], axis=1)

        results_df.drop(columns=["EDUCYRS"], inplace=True)

    # QUIP
    # check if columns are in data_df
    if all(col in data_df.columns for col in ["CNTRLGMB", "TMGAMBLE", "CNTRLSEX", "TMSEX", "CNTRLBUY", "TMBUY", "CNTRLEAT", "TMEAT", "TMTORACT", "TMTMTACT", "TMTRWD"]):
        # Sections A-D: Add 1 point if either question is 'Yes' (1)
        for section, questions in [("A", ["CNTRLGMB", "TMGAMBLE"]), ("B", ["CNTRLSEX", "TMSEX"]), ("C", ["CNTRLBUY", "TMBUY"]), ("D", ["CNTRLEAT", "TMEAT"])]:
            results_df[f"QUIP_Section_{section}"] = data_df[questions].apply(lambda row: np.nan if row.isna().any() else 1 if row.max() == 1 else 0, axis=1)

        # Section E: Add 1 point for each 'Yes' (1) answer
        section_e_questions = ["TMTORACT", "TMTMTACT", "TMTRWD"]
        results_df["QUIP_Section_E"] = data_df[section_e_questions].apply(lambda row: np.nan if row.isna().any() else sum(row == 1), axis=1)

        # Sum all points for overall QUIP score
        quip_sections = [f"QUIP_Section_{sec}" for sec in ["A", "B", "C", "D"]] + ["QUIP_Section_E"]
        results_df["QUIP-Score"] = results_df.apply(compute_score, cols=quip_sections, axis=1)
        # drop quip_sections from data_df
        results_df.drop(columns=quip_sections, inplace=True)

    # RBDSQ - REM
    rbdsq_vars = ["DRMVIVID", "DRMAGRAC", "DRMNOCTB", "SLPLMBMV", "SLPINJUR", "DRMVERBL", "DRMFIGHT", "DRMUMV", "DRMOBJFL", "MVAWAKEN", "DRMREMEM", "SLPDSTRB"]
    # check if columns are in data_df
    if all(col in data_df.columns for col in rbdsq_vars):
        # Sum the responses for RBDSQ score
        results_df["RBD-REM-Score"] = data_df.apply(compute_score, cols=rbdsq_vars, axis=1)

        # RBD Positive: RBDSQ Score >= 5; RBD Negative: RBDSQ Score < 5
        # RBD Positive = 1; RBD Negative = 0
        results_df["RBD-REM-Positive"] = results_df["RBD-REM-Score"].apply(lambda x: 1 if x >= 5 else 0 if x < 5 else np.nan)

    # SCOPA-AUT

    # Define the questionnaire items for each subscore category
    gastrointestinal_vars = ["SCAU1", "SCAU2", "SCAU3", "SCAU4", "SCAU5", "SCAU6", "SCAU7"]
    urinary_vars = ["SCAU8", "SCAU9", "SCAU10", "SCAU11", "SCAU12", "SCAU13"]
    cardiovascular_vars = ["SCAU14", "SCAU15", "SCAU16"]
    thermoregulatory_vars = ["SCAU17", "SCAU18", "SCAU20", "SCAU21"]
    pupillomotor_vars = ["SCAU19"]
    sexual_dysfunction_vars = ["SCAU22", "SCAU23", "SCAU24", "SCAU25"]

    # Scoring function that handles special conditions for '9' responses
    def scopa_score(questionnaire_items, df, score=3):
        # Each response of '9' in certain questions should be handled as 3 points, except in the sexual dysfunction category
        df = df[questionnaire_items].replace(9, score)
        return df.apply(compute_score, cols=questionnaire_items, axis=1)

    # check if columns are in data_df
    if all(col in data_df.columns for col in gastrointestinal_vars + urinary_vars + cardiovascular_vars + thermoregulatory_vars + pupillomotor_vars + sexual_dysfunction_vars):

        # Compute each subscore
        results_df["SCOPA-Gastrointestinal"] = scopa_score(gastrointestinal_vars, data_df)
        results_df["SCOPA-Urinary"] = scopa_score(urinary_vars, data_df)
        results_df["SCOPA-Cardiovascular"] = scopa_score(cardiovascular_vars, data_df)
        results_df["SCOPA-Thermoregulatory"] = scopa_score(thermoregulatory_vars, data_df)
        results_df["SCOPA-Pupillomotor"] = scopa_score(pupillomotor_vars, data_df)
        results_df["SCOPA-Sexual-Dysfunction"] = scopa_score(sexual_dysfunction_vars, data_df, score=0)

        # Compute the total SCOPA-AUT score by summing all subscores
        scopa_categories = ["SCOPA-Gastrointestinal", "SCOPA-Urinary", "SCOPA-Cardiovascular", "SCOPA-Thermoregulatory", "SCOPA-Pupillomotor", "SCOPA-Sexual-Dysfunction"]
        scopa_without_sexual = ["SCOPA-Gastrointestinal", "SCOPA-Urinary", "SCOPA-Cardiovascular", "SCOPA-Thermoregulatory", "SCOPA-Pupillomotor"]
        results_df["SCOPA-Score"] = results_df.apply(compute_score, cols=scopa_categories, axis=1)
        results_df["SCOPA-Score-NoSex"] = results_df.apply(compute_score, cols=scopa_without_sexual, axis=1)

    # STAI
    def compute_stai_scores(df):

        results_df = pd.DataFrame(data_df["PATNO"].unique(), columns=["PATNO"])
        # Define the columns for STAI-State and STAI-Trait, adjust according to your actual DataFrame columns
        stai_state_columns = [
            "STAIAD1",
            "STAIAD2",
            "STAIAD3",
            "STAIAD4",
            "STAIAD5",
            "STAIAD6",
            "STAIAD7",
            "STAIAD8",
            "STAIAD9",
            "STAIAD10",
            "STAIAD11",
            "STAIAD12",
            "STAIAD13",
            "STAIAD14",
            "STAIAD15",
            "STAIAD16",
            "STAIAD17",
            "STAIAD18",
            "STAIAD19",
            "STAIAD20",
        ]
        stai_trait_columns = [
            "STAIAD21",
            "STAIAD22",
            "STAIAD23",
            "STAIAD24",
            "STAIAD25",
            "STAIAD26",
            "STAIAD27",
            "STAIAD28",
            "STAIAD29",
            "STAIAD30",
            "STAIAD31",
            "STAIAD32",
            "STAIAD33",
            "STAIAD34",
            "STAIAD35",
            "STAIAD36",
            "STAIAD37",
            "STAIAD38",
            "STAIAD39",
            "STAIAD40",
        ]

        # Reverse scoring indices for State and Trait anxiety scales
        state_reverse_column = ["STAIAD1", "STAIAD2", "STAIAD5", "STAIAD8", "STAIAD10", "STAIAD11", "STAIAD15", "STAIAD16", "STAIAD19", "STAIAD20"]
        trait_reverse_column = ["STAIAD21", "STAIAD23", "STAIAD26", "STAIAD27", "STAIAD30", "STAIAD33", "STAIAD34", "STAIAD36", "STAIAD39"]

        # Function to handle reverse scoring
        def reverse_score(value):
            if np.isnan(value):
                return value
            else:
                return 5 - value

        # Compute total scores, if all columns are present. Reverse scoring is applied to specific columns
        if all(col in df.columns for col in stai_state_columns):
            # Apply reverse scoring for STAI state columns
            for column in state_reverse_column:
                df.loc[:, column] = df.loc[:, column].apply(reverse_score)

            # append to results_df
            results_df["STAI-State"] = df.apply(compute_score, cols=stai_state_columns, axis=1)

        if all(col in df.columns for col in stai_trait_columns):
            # Apply reverse scoring for STAI trait columns
            for column in trait_reverse_column:
                df.loc[:, column] = df.loc[:, column].apply(reverse_score)

            # append to results_df
            results_df["STAI-Trait"] = df.apply(compute_score, cols=stai_trait_columns, axis=1)

        if all(col in df.columns for col in stai_state_columns + stai_trait_columns):
            results_df["STAI-Score"] = results_df.apply(compute_score, cols=["STAI-State", "STAI-Trait"], axis=1)

        return results_df

    STAI_df = compute_stai_scores(data_df)
    # merge STAI_df with results_df
    results_df = pd.merge(results_df, STAI_df, on="PATNO", how="left")

    # UPSIT
    # get total score already computed
    if "TOTAL-CORRECT" in data_df.columns:

        # Anosmia: 0; Hyposmia: 1; Normosmia: 2
        def categorize_upsit_score(row):
            if row["SEX"] == 1:  # 1: Male
                if row["UPSIT-Score"] <= 18:
                    return 0
                elif 19 <= row["UPSIT-Score"] <= 33:
                    return 1
                elif row["UPSIT-Score"] >= 34:
                    return 2
            elif row["SEX"] == 0:  # 0: Female
                if row["UPSIT-Score"] <= 18:
                    return 0
                elif 19 <= row["UPSIT-Score"] <= 34:
                    return 1
                elif row["UPSIT-Score"] >= 35:
                    return 2

        # 0: Hyposmia; 1: Normosmia
        def categorize_upsit_score_v2(row):  # from paper https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10115503/

            if row["SEX"] == 0:
                if row["AGE_AT_VISIT"] >= 50 and row["AGE_AT_VISIT"] <= 54 and row["UPSIT-Score"] <= 32:
                    return 0
                elif row["AGE_AT_VISIT"] >= 55 and row["AGE_AT_VISIT"] <= 59 and row["UPSIT-Score"] <= 32:
                    return 0
                elif row["AGE_AT_VISIT"] >= 60 and row["AGE_AT_VISIT"] <= 64 and row["UPSIT-Score"] <= 30:
                    return 0
                elif row["AGE_AT_VISIT"] >= 65 and row["AGE_AT_VISIT"] <= 69 and row["UPSIT-Score"] <= 28:
                    return 0
                elif row["AGE_AT_VISIT"] >= 70 and row["AGE_AT_VISIT"] <= 74 and row["UPSIT-Score"] <= 26:
                    return 0
                elif row["AGE_AT_VISIT"] >= 75 and row["AGE_AT_VISIT"] <= 79 and row["UPSIT-Score"] <= 24:
                    return 0
                elif row["AGE_AT_VISIT"] >= 80 and row["UPSIT-Score"] <= 22:
                    return 0
                else:
                    return 1

            if row["SEX"] == 1:
                if row["AGE_AT_VISIT"] >= 50 and row["AGE_AT_VISIT"] <= 54 and row["UPSIT-Score"] <= 30:
                    return 0
                elif row["AGE_AT_VISIT"] >= 55 and row["AGE_AT_VISIT"] <= 59 and row["UPSIT-Score"] <= 28:
                    return 0
                elif row["AGE_AT_VISIT"] >= 60 and row["AGE_AT_VISIT"] <= 64 and row["UPSIT-Score"] <= 26:
                    return 0
                elif row["AGE_AT_VISIT"] >= 65 and row["AGE_AT_VISIT"] <= 69 and row["UPSIT-Score"] <= 24:
                    return 0
                elif row["AGE_AT_VISIT"] >= 70 and row["AGE_AT_VISIT"] <= 74 and row["UPSIT-Score"] <= 23:
                    return 0
                elif row["AGE_AT_VISIT"] >= 75 and row["AGE_AT_VISIT"] <= 79 and row["UPSIT-Score"] <= 21:
                    return 0
                elif row["AGE_AT_VISIT"] >= 80 and row["UPSIT-Score"] <= 18:
                    return 0
                else:
                    return 1

        results_df["UPSIT-Score"] = data_df["TOTAL-CORRECT"]
        if not demographics_path:
            raise ValueError(
                "demographics_path is required to compute UPSIT category scores. "
                "Pass the path to your Demographics CSV as demographics_path."
            )
        demographics = pd.read_csv(demographics_path, usecols=["PATNO", "SEX"])
        # merge variable SEX
        results_df = pd.merge(results_df, demographics, on="PATNO", how="left")
        # UPSIT severity categories (Anosmia: 0-18, Hyposmia: 19-33, Normosmia: 34-40)
        results_df["UPSIT-Category"] = results_df.apply(categorize_upsit_score, axis=1)
        results_df["UPSIT-Category-v2"] = results_df.apply(categorize_upsit_score_v2, axis=1)

        # drop SEX variable
        results_df.drop(columns=["SEX"], inplace=True)

    return results_df


def compute_datscan_measures(df):

    # DOMSIDE codes: '1' for Left, '2' for Right, '3' for Symmetric

    # Mean Caudate and Putamen
    df["MEAN_CAUDATE"] = (df["CAUDATE_R"] + df["CAUDATE_L"]) / 2
    df["MEAN_PUTAMEN"] = (df["PUTAMEN_R"] + df["PUTAMEN_L"]) / 2

    # Mean Striatum (average of Caudate and Putamen both sides)
    df["MEAN_STRIATUM"] = (df["CAUDATE_R"] + df["CAUDATE_L"] + df["PUTAMEN_R"] + df["PUTAMEN_L"]) / 4

    # Count Density Ratio (Caudate to Putamen ratio)
    df["CAUD_PUTA_RATIO"] = (df["MEAN_CAUDATE"] / df["MEAN_PUTAMEN"]).replace([np.inf, -np.inf], np.nan)

    # Asymmetry Index
    df["STRIATUM_L"] = df["CAUDATE_L"] + df["PUTAMEN_L"]
    df["STRIATUM_R"] = df["CAUDATE_R"] + df["PUTAMEN_R"]
    df["ASYMMETRY_INDEX"] = 100 * (df["STRIATUM_L"] - df["STRIATUM_R"]) / ((df["STRIATUM_L"] + df["STRIATUM_R"]) / 2)

    return df


def compute_concept_scores(data_df):

    results_df = pd.DataFrame(data_df["PATNO"].unique(), columns=["PATNO"])

    # DOMÍNIOS MDS_II e MDS_III
    Fala = ["NP2SPCH", "NP3SPCH"]
    Rigidez = ["NP3RIGLL", "NP3RIGLU", "NP3RIGN", "NP3RIGRL", "NP3RIGRU"]
    Tremor = ["NP3KTRML", "NP3KTRMR", "NP3PTRML", "NP3PTRMR", "NP3RTALJ", "NP3RTALL", "NP3RTALU", "NP3RTARL", "NP3RTARU", "NP3RTCON"]
    Marcha_Estabilidade_Postural = ["NP2WALK", "NP2FREZ", "NP3RISNG", "NP3GAIT", "NP3FRZGT", "NP3PSTBL", "NP3POSTR"]
    Bradicinesia = ["NP3FTAPR", "NP3FTAPL", "NP3HMOVR", "NP3HMOVL", "NP3PRSPR", "NP3PRSPL", "NP3TTAPR", "NP3TTAPL", "NP3LGAGR", "NP3LGAGL", "NP3BRADY"]
    Left_symp = ["NP3FTAPL", "NP3HMOVL", "NP3KTRML", "NP3LGAGL", "NP3PRSPL", "NP3PTRML", "NP3RIGLL", "NP3RIGLU", "NP3RTALL", "NP3RTALU", "NP3TTAPL"]
    Right_symp = ["NP3FTAPR", "NP3HMOVR", "NP3KTRMR", "NP3LGAGR", "NP3PRSPR", "NP3PTRMR", "NP3RIGRL", "NP3RIGRU", "NP3RTARL", "NP3RTARU", "NP3TTAPR"]

    # MDS_IV
    Discinesia = ["NP4WDYSK"]
    Disc_impact = ["NP4DYSKI"]
    Disc_time_func_impact = ["NP4WDYSK", "NP4DYSKI"]
    Off_time = ["NP4OFF"]
    Func_impact_motor = ["NP4FLCTI"]
    Off_time_func_impact = ["NP4OFF", "NP4FLCTI"]

    # MoCA
    visuospatial = ["MCAALTTM", "MCACUBE", "MCACLCKC", "MCACLCKN", "MCACLCKH"]
    Naming = ["MCALION", "MCARHINO", "MCACAMEL"]
    Attention = ["MCAFDS", "MCABDS", "MCAVIGIL", "MCASER7"]
    Language = ["MCASNTNC", "MCAVF"]
    Language_n_words = ["MCAVFNUM"]
    Abstraction = ["MCAABSTR"]
    Late_evocation = ["MCAREC1", "MCAREC2", "MCAREC3", "MCAREC4", "MCAREC5"]
    Orientation = ["MCADATE", "MCAMONTH", "MCAYR", "MCADAY", "MCAPLACE", "MCACITY"]

    concepts = {
        "Fala": Fala,
        "Rigidez": Rigidez,
        "Tremor": Tremor,
        "Marcha-Estabilidade-Postural": Marcha_Estabilidade_Postural,
        "Bradicinesia": Bradicinesia,
        "Left-symp": Left_symp,
        "Right-symp": Right_symp,
        "Discinesia": Discinesia,
        "Disc-impact": Disc_impact,
        "Disc-time-func-impact": Disc_time_func_impact,
        "Off-time": Off_time,
        "Func-impact-motor": Func_impact_motor,
        "Off-time-func-impact": Off_time_func_impact,
        "visuospatial": visuospatial,
        "Naming": Naming,
        "Attention": Attention,
        "Language": Language,
        "Language-n-words": Language_n_words,
        "Abstraction": Abstraction,
        "Late-evocation": Late_evocation,
        "Orientation": Orientation,
    }

    for concept_name, concept_columns in concepts.items():
        if all(col in data_df.columns for col in concept_columns):
            results_df[f"CONCEPT-{concept_name}"] = data_df.apply(compute_score, cols=concept_columns, axis=1)

    return results_df


if __name__ == "__main__":
    import argparse as _ap
    _p = _ap.ArgumentParser(description="Compute clinical scale scores from raw PPMI data")
    _p.add_argument("--clinical_data", type=str, required=True, help="Path to raw longitudinal clinical CSV")
    _p.add_argument("--education_data", type=str, default=None, help="Path to Socio-Economics CSV (for adjusted MoCA)")
    _p.add_argument("--demographics_data", type=str, default=None, help="Path to Demographics CSV (for UPSIT categories)")
    _p.add_argument("--output", type=str, default="clinical_scales_output.csv", help="Output CSV path")
    _args = _p.parse_args()

    all_clin = pd.read_csv(_args.clinical_data, low_memory=False)
    time_points = [
        "BLSC",
        "SC",
        "BL",
        "PW",
        "R01",
        "R04",
        "R06",
        "R08",
        "R10",
        "R12",
        "R13",
        "R14",
        "R15",
        "R16",
        "R17",
        "R18",
        "R19",
        "RS1",
        "ST",
        "U01",
        "U02",
        "V01",
        "V02",
        "V03",
        "V04",
        "V05",
        "V06",
        "V07",
        "V08",
        "V09",
        "V10",
        "V11",
        "V12",
        "V13",
        "V14",
        "V15",
        "V16",
        "V17",
        "V18",
        "V19",
        "V20",
    ]

    # create dataframe with only PATNO from all_clin
    results_df = pd.DataFrame(all_clin["PATNO"].unique(), columns=["PATNO"])

    for TP in tqdm(time_points):
        tp_clin = filter_timepoint(all_clin, TP)

        # if there is no data for this timepoint, continue to the next one
        if tp_clin is None:
            continue

        TP_df = pd.DataFrame(tp_clin["PATNO"].unique(), columns=["PATNO"])

        # compute TD_PIGD
        TD_PIGD_df = compute_TD_PIGD(tp_clin)

        # compute Motor Assessments
        motor = compute_motor_assessments(tp_clin)

        # compute Non-Motor Assessments
        non_motor = compute_non_motor_assessments(
            tp_clin,
            education_path=_args.education_data,
            demographics_path=_args.demographics_data,
        )

        # compute Concept Scores
        concept_scores = compute_concept_scores(tp_clin)

        # merge TD_PIGD_df, motor and non_motor
        TP_df = pd.merge(TP_df, TD_PIGD_df, on="PATNO", how="left")
        TP_df = pd.merge(TP_df, motor, on="PATNO", how="left")
        TP_df = pd.merge(TP_df, non_motor, on="PATNO", how="left")
        TP_df = pd.merge(TP_df, concept_scores, on="PATNO", how="left")

        # except for PATNO, include "COMPUTE_{TP}_" in the column names
        TP_df.columns = [f"COMPUTE_{TP}_{col}" if col != "PATNO" else col for col in TP_df.columns]

        # merge with results_df
        results_df = pd.merge(results_df, TP_df, on="PATNO", how="left")

    # save results_df
    results_df.to_csv(_args.output, index=False)
    all_clin = pd.merge(all_clin, results_df, on="PATNO", how="left")
