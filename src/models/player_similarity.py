import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity


DATA_FILE = "data/processed/player_features.csv"


FEATURES = [
    "passes_per90",
    "completed_passes_per90",
    "pass_accuracy",
    "shots_per90",
    "xg_per90",
    "carries_per90",
    "pressures_per90",
    "duels_per90",
    "interceptions_per90",
    "ball_recoveries_per90"
]


def load_player_data():

    df = pd.read_csv(DATA_FILE)

    return df


def prepare_features(df):

    X = df[FEATURES].copy()

    # Safety against missing values
    X = X.fillna(0)

    # Features have very different scales.
    # StandardScaler puts them on comparable scales.
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X_scaled


def build_similarity_matrix(X_scaled):

    similarity_matrix = cosine_similarity(
        X_scaled
    )

    return similarity_matrix


def find_similar_players(
    player_name,
    df,
    similarity_matrix,
    top_n=5
):

    # Case-insensitive search
    matches = df[
        df["player"].str.lower()
        == player_name.lower()
    ]

    if matches.empty:

        print(
            f'\nPlayer "{player_name}" '
            f"not found in dataset."
        )

        return None

    player_index = matches.index[0]

    similarities = list(
        enumerate(
            similarity_matrix[player_index]
        )
    )

    # Highest similarity first
    similarities = sorted(
        similarities,
        key=lambda x: x[1],
        reverse=True
    )

    results = []

    for index, score in similarities:

        # Don't recommend the same player
        if index == player_index:
            continue

        player = df.iloc[index]

        results.append({

            "Player": player["player"],

            "Similarity %":
                round(score * 100, 2),

            "Minutes":
                int(player["minutes"]),

            "Passes/90":
                round(player["passes_per90"], 2),

            "Shots/90":
                round(player["shots_per90"], 2),

            "xG/90":
                round(player["xg_per90"], 2),

            "Carries/90":
                round(player["carries_per90"], 2),

            "Pressures/90":
                round(player["pressures_per90"], 2),

            "Duels/90":
                round(player["duels_per90"], 2)

        })

        if len(results) == top_n:
            break

    return pd.DataFrame(results)


if __name__ == "__main__":

    print("\n======================================")
    print("      SQUADSYNC PLAYER SIMILARITY")
    print("======================================\n")

    df = load_player_data()

    print(
        f"Players available: {len(df)}"
    )

    X_scaled = prepare_features(df)

    similarity_matrix = (
        build_similarity_matrix(X_scaled)
    )

    print(
        "\nSimilarity model ready!"
    )

    print("\nSome available players:\n")

    print(
        df["player"]
        .head(15)
        .to_string(index=False)
    )

    print("\n--------------------------------------")

    player_name = input(
        "\nEnter player name: "
    ).strip()

    results = find_similar_players(
        player_name,
        df,
        similarity_matrix,
        top_n=5
    )

    if results is not None:

        print(
            f"\nTop 5 players similar to "
            f"{player_name}:\n"
        )

        print(
            results.to_string(
                index=False
            )
        )

    print(
        "\n======================================"
    )