from statsbombpy import sb
import pandas as pd


MATCH_ID = 3895302


def load_events(match_id):
    """Load StatsBomb events for a match."""
    return sb.events(match_id=match_id)


def get_team_summary(events):
    """
    Calculate basic analytics for each team.
    """

    teams = events["team"].dropna().unique()

    summaries = []

    for team in teams:

        team_events = events[events["team"] == team]

        # -------------------------
        # PASSES
        # -------------------------

        passes = team_events[
            team_events["type"] == "Pass"
        ]

        total_passes = len(passes)

        # StatsBomb generally stores NaN in pass_outcome
        # when a pass was successfully completed.
        completed_passes = passes["pass_outcome"].isna().sum()

        if total_passes > 0:
            pass_accuracy = (
                completed_passes / total_passes
            ) * 100
        else:
            pass_accuracy = 0

        # -------------------------
        # SHOTS
        # -------------------------

        shots = team_events[
            team_events["type"] == "Shot"
        ]

        total_shots = len(shots)

        shots_on_target = shots[
            shots["shot_outcome"].isin(
                ["Goal", "Saved"]
            )
        ].shape[0]

        # -------------------------
        # GOALS
        # -------------------------

        goals = shots[
            shots["shot_outcome"] == "Goal"
        ].shape[0]

        # -------------------------
        # xG
        # -------------------------

        total_xg = shots[
            "shot_statsbomb_xg"
        ].fillna(0).sum()

        # -------------------------
        # OTHER EVENTS
        # -------------------------

        pressures = len(
            team_events[
                team_events["type"] == "Pressure"
            ]
        )

        carries = len(
            team_events[
                team_events["type"] == "Carry"
            ]
        )

        summary = {
            "Team": team,
            "Goals": goals,
            "Shots": total_shots,
            "Shots On Target": shots_on_target,
            "xG": round(total_xg, 2),
            "Passes": total_passes,
            "Completed Passes": completed_passes,
            "Pass Accuracy %": round(pass_accuracy, 2),
            "Pressures": pressures,
            "Carries": carries
        }

        summaries.append(summary)

    return pd.DataFrame(summaries)


if __name__ == "__main__":

    print("\n====================================")
    print("       SQUADSYNC MATCH ANALYSIS")
    print("====================================\n")

    print(f"Loading match: {MATCH_ID}")

    events = load_events(MATCH_ID)

    print("Data loaded successfully!\n")

    summary = get_team_summary(events)

    print(summary.to_string(index=False))

    print("\n====================================")