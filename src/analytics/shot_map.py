from statsbombpy import sb
from mplsoccer import Pitch
import matplotlib.pyplot as plt


MATCH_ID = 3895302


def load_shots(match_id):

    events = sb.events(match_id=match_id)

    shots = events[
        events["type"] == "Shot"
    ].copy()

    return shots


def create_shot_map(shots):

    teams = shots["team"].dropna().unique()

    for team in teams:

        team_shots = shots[
            shots["team"] == team
        ]

        pitch = Pitch(
            pitch_type="statsbomb",
            pitch_color="white",
            line_color="black"
        )

        fig, ax = pitch.draw(figsize=(12, 8))

        for _, shot in team_shots.iterrows():

            location = shot["location"]

            if not isinstance(location, list):
                continue

            x = location[0]
            y = location[1]

            xg = shot["shot_statsbomb_xg"]

            if xg != xg:
                xg = 0

            is_goal = shot["shot_outcome"] == "Goal"

            marker = "*" if is_goal else "o"

            pitch.scatter(
                x,
                y,
                s=150 + (xg * 900),
                marker=marker,
                ax=ax
            )

        total_xg = team_shots[
            "shot_statsbomb_xg"
        ].fillna(0).sum()

        goals = (
            team_shots["shot_outcome"] == "Goal"
        ).sum()

        ax.set_title(
            f"{team}\n"
            f"Shots: {len(team_shots)} | "
            f"xG: {total_xg:.2f} | "
            f"Goals: {goals}",
            fontsize=16
        )

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":

    print("Loading shot data...")

    shots = load_shots(MATCH_ID)

    print(f"Total shots: {len(shots)}")

    create_shot_map(shots)