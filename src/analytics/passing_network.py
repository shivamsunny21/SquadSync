from statsbombpy import sb
from mplsoccer import Pitch
import matplotlib.pyplot as plt
import pandas as pd
import networkx as nx


MATCH_ID = 3895302
TEAM = "Bayer Leverkusen"


def load_passes(match_id, team):

    events = sb.events(match_id=match_id)

    team_events = events[
        events["team"] == team
    ].copy()

    # Find team's first substitution
    substitutions = team_events[
        team_events["type"] == "Substitution"
    ]

    if not substitutions.empty:
        first_sub_minute = substitutions["minute"].min()
    else:
        first_sub_minute = 90

    print(
        f"Passing network period: "
        f"0-{first_sub_minute} minutes"
    )

    # Only events before first substitution
    team_events = team_events[
        team_events["minute"] < first_sub_minute
    ]

    passes = team_events[
        team_events["type"] == "Pass"
    ].copy()

    # Completed passes only
    passes = passes[
        passes["pass_outcome"].isna()
    ]

    passes = passes.dropna(
        subset=[
            "player",
            "pass_recipient",
            "location"
        ]
    )

    return passes


def get_player_positions(passes):

    positions = []

    for player in passes["player"].unique():

        player_passes = passes[
            passes["player"] == player
        ]

        x_values = []
        y_values = []

        for location in player_passes["location"]:

            if isinstance(location, list):
                x_values.append(location[0])
                y_values.append(location[1])

        if len(x_values) > 0:

            positions.append({
                "player": player,
                "x": sum(x_values) / len(x_values),
                "y": sum(y_values) / len(y_values),
                "passes": len(player_passes)
            })

    return pd.DataFrame(positions)


def get_pass_connections(passes):

    connections = (
        passes
        .groupby(["player", "pass_recipient"])
        .size()
        .reset_index(name="pass_count")
    )

    return connections


def short_name(name):

    parts = name.split()

    if len(parts) == 1:
        return name

    return parts[-1]

def calculate_network_metrics(passes):

    # Directed graph:
    # Player A -> Player B
    G = nx.DiGraph()

    connections = get_pass_connections(passes)

    for _, row in connections.iterrows():

        passer = row["player"]
        receiver = row["pass_recipient"]
        count = row["pass_count"]

        G.add_edge(
            passer,
            receiver,
            weight=count
        )

    # -------------------------
    # PASSING VOLUME
    # -------------------------

    pass_counts = (
        passes["player"]
        .value_counts()
    )

    most_involved = pass_counts.index[0]
    most_involved_count = pass_counts.iloc[0]

    # -------------------------
    # STRONGEST CONNECTION
    # -------------------------

    strongest = connections.sort_values(
        "pass_count",
        ascending=False
    ).iloc[0]

    # -------------------------
    # CENTRALITY
    # -------------------------

    degree_centrality = nx.degree_centrality(G)

    betweenness = nx.betweenness_centrality(G)

    top_degree = max(
        degree_centrality,
        key=degree_centrality.get
    )

    top_betweenness = max(
        betweenness,
        key=betweenness.get
    )

    # -------------------------
    # NETWORK DENSITY
    # -------------------------

    density = nx.density(G)

    return {
        "most_involved": most_involved,
        "most_involved_count": most_involved_count,

        "strongest_passer": strongest["player"],
        "strongest_receiver": strongest["pass_recipient"],
        "strongest_count": strongest["pass_count"],

        "top_degree": top_degree,
        "degree_score": degree_centrality[top_degree],

        "top_betweenness": top_betweenness,
        "betweenness_score": betweenness[top_betweenness],

        "density": density
    }


def generate_tactical_summary(metrics):

    most_involved = metrics["most_involved"]
    pass_count = metrics["most_involved_count"]

    strongest_passer = metrics["strongest_passer"]
    strongest_receiver = metrics["strongest_receiver"]
    strongest_count = metrics["strongest_count"]

    central_player = metrics["top_degree"]
    bridge_player = metrics["top_betweenness"]

    density = metrics["density"]

    print("\n====================================")
    print("       TACTICAL SUMMARY")
    print("====================================\n")

    print(
        f"{most_involved} was the highest-volume passer "
        f"with {pass_count} completed passes."
    )

    print(
        f"The strongest passing route was "
        f"{strongest_passer} -> {strongest_receiver}, "
        f"with {strongest_count} completed passes."
    )

    print(
        f"{central_player} had the highest degree centrality, "
        f"indicating broad direct connectivity within the "
        f"team's passing network."
    )

    print(
        f"{bridge_player} recorded the highest betweenness "
        f"centrality, suggesting an important bridging role "
        f"between parts of the passing structure."
    )

    print(
        f"The passing network density was {density:.3f}."
    )

    print(
        "\nNote: These statements describe measurable "
        "passing-network patterns and should not be treated "
        "as complete tactical conclusions."
    )

    print("\n====================================")

def create_network(passes):

    positions = get_player_positions(passes)

    connections = get_pass_connections(passes)

    pitch = Pitch(
        pitch_type="statsbomb",
        pitch_color="white",
        line_color="black"
    )

    fig, ax = pitch.draw(figsize=(14, 9))

    # --------------------------
    # DRAW CONNECTIONS
    # --------------------------

    for _, connection in connections.iterrows():

        passer = connection["player"]
        receiver = connection["pass_recipient"]
        count = connection["pass_count"]

        # Ignore very weak connections
        if count < 4:
            continue

        passer_position = positions[
            positions["player"] == passer
        ]

        receiver_position = positions[
            positions["player"] == receiver
        ]

        if (
            passer_position.empty or
            receiver_position.empty
        ):
            continue

        x1 = passer_position.iloc[0]["x"]
        y1 = passer_position.iloc[0]["y"]

        x2 = receiver_position.iloc[0]["x"]
        y2 = receiver_position.iloc[0]["y"]

        # More passes = thicker line
        width = 0.5 + (count * 0.12)

        pitch.lines(
            x1,
            y1,
            x2,
            y2,
            linewidth=width,
            alpha=0.35,
            ax=ax
        )

    # --------------------------
    # DRAW PLAYERS
    # --------------------------

    for _, player in positions.iterrows():

        x = player["x"]
        y = player["y"]

        pass_count = player["passes"]

        # More involvement = bigger node
        node_size = 300 + (pass_count * 8)

        pitch.scatter(
            x,
            y,
            s=node_size,
            ax=ax,
            zorder=3
        )

        ax.text(
            x,
            y,
            short_name(player["player"]),
            ha="center",
            va="center",
            fontsize=9,
            zorder=4
        )

    # --------------------------
    # TITLE
    # --------------------------

    ax.set_title(
        f"{TEAM}\nPassing Network",
        fontsize=18
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    print("\n====================================")
    print("      SQUADSYNC PASSING NETWORK")
    print("====================================\n")

    print(f"Match ID: {MATCH_ID}")
    print(f"Team: {TEAM}\n")

    passes = load_passes(
        MATCH_ID,
        TEAM
    )

    print(
        f"\nCompleted passes used: {len(passes)}"
    )

    metrics = calculate_network_metrics(passes)
    generate_tactical_summary(metrics)

    print("\n====================================")
    print("       NETWORK INTELLIGENCE")
    print("====================================")

    print(
        "\nMost involved passer:",
        metrics["most_involved"]
    )

    print(
        "Completed passes:",
        metrics["most_involved_count"]
    )

    print(
        "\nStrongest passing connection:"
    )

    print(
        metrics["strongest_passer"],
        "->",
        metrics["strongest_receiver"],
        f'({metrics["strongest_count"]} passes)'
    )

    print(
        "\nHighest degree centrality:",
        metrics["top_degree"],
        f'({metrics["degree_score"]:.3f})'
    )

    print(
        "Highest betweenness centrality:",
        metrics["top_betweenness"],
        f'({metrics["betweenness_score"]:.3f})'
    )

    print(
        "Network density:",
        f'{metrics["density"]:.3f}'
    )

    print("\n====================================\n")

    create_network(passes)