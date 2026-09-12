from statsbombpy import sb


def get_competitions():
    competitions = sb.competitions()
    return competitions


def get_matches(competition_id, season_id):
    matches = sb.matches(
        competition_id=competition_id,
        season_id=season_id
    )
    return matches


def get_match_events(match_id):
    events = sb.events(match_id=match_id)
    return events


if __name__ == "__main__":

    MATCH_ID = 3895302

    print(f"Loading events for match {MATCH_ID}...\n")

    events = get_match_events(MATCH_ID)

    print("Events loaded successfully!\n")

    print("Total events:", len(events))

    print("\nAvailable columns:")
    print(events.columns.tolist())

    print("\nFirst 10 events:\n")

    print(
        events[
            [
                "minute",
                "second",
                "team",
                "player",
                "type"
            ]
        ].head(10).to_string(index=False)
    )