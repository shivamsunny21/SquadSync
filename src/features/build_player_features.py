import pandas as pd


INPUT_FILE = "data/processed/player_multi_match.csv"
OUTPUT_FILE = "data/processed/player_features.csv"

# Players with extremely low minutes should not be used
# for similarity modelling.
MIN_MINUTES = 180


def load_data():

    print("Loading multi-match player data...")

    df = pd.read_csv(INPUT_FILE)

    return df


def aggregate_players(df):

    print("Aggregating player statistics...")

    # Same player can theoretically appear for different teams,
    # therefore player_id is our primary identifier.

    player_profiles = (
        df.groupby(
            ["player_id", "player"],
            as_index=False
        )
        .agg({

            "minutes": "sum",

            "passes": "sum",
            "completed_passes": "sum",

            "shots": "sum",
            "goals": "sum",
            "xg": "sum",

            "carries": "sum",
            "pressures": "sum",
            "duels": "sum",
            "interceptions": "sum",
            "ball_recoveries": "sum",

            "match_id": "nunique"
        })
    )

    player_profiles = player_profiles.rename(
        columns={
            "match_id": "matches"
        }
    )

    return player_profiles


def add_per90_features(df):

    print("Creating per-90 features...")

    stats = [
        "passes",
        "completed_passes",
        "shots",
        "goals",
        "xg",
        "carries",
        "pressures",
        "duels",
        "interceptions",
        "ball_recoveries"
    ]

    for stat in stats:

        df[f"{stat}_per90"] = (
            df[stat] / df["minutes"]
        ) * 90

    # Pass completion percentage

    df["pass_accuracy"] = (
        df["completed_passes"] /
        df["passes"].replace(0, pd.NA)
    ) * 100

    df["pass_accuracy"] = (
        df["pass_accuracy"]
        .fillna(0)
    )

    return df


def filter_players(df):

    print(
        f"Filtering players with less than "
        f"{MIN_MINUTES} minutes..."
    )

    return df[
        df["minutes"] >= MIN_MINUTES
    ].copy()


if __name__ == "__main__":

    print("\n======================================")
    print("     SQUADSYNC FEATURE ENGINEERING")
    print("======================================\n")

    data = load_data()

    print(
        f"Player-match records loaded: {len(data)}"
    )

    profiles = aggregate_players(data)

    print(
        f"Players before minute filter: "
        f"{len(profiles)}"
    )

    profiles = filter_players(profiles)

    profiles = add_per90_features(profiles)

    # Sort by minutes played
    profiles = profiles.sort_values(
        "minutes",
        ascending=False
    )

    # Round numerical values
    per90_columns = [
        column
        for column in profiles.columns
        if "_per90" in column
    ]

    profiles[per90_columns] = (
        profiles[per90_columns].round(2)
    )

    profiles["pass_accuracy"] = (
        profiles["pass_accuracy"].round(2)
    )

    print(
        f"Players after minute filter: "
        f"{len(profiles)}"
    )

    print("\nTop player profiles:\n")

    display_columns = [
        "player",
        "matches",
        "minutes",
        "passes_per90",
        "shots_per90",
        "xg_per90",
        "carries_per90",
        "pressures_per90",
        "duels_per90",
        "interceptions_per90",
        "pass_accuracy"
    ]

    print(
        profiles[
            display_columns
        ].head(15).to_string(index=False)
    )

    profiles.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"\nSaved ML-ready player features to:\n"
        f"{OUTPUT_FILE}"
    )