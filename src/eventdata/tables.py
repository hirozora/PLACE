"""Vocabulary of the event records and the seven position groups."""

VOCAB = {
    "event_name": ["Duel", "Foul", "Free Kick", "Goalkeeper leaving line", "Interruption", "Offside", "Others on the ball",
                   "Pass", "Save attempt", "Shot"],
    "sub_event_name": ["", "Acceleration", "Air duel", "Ball out of the field", "Clearance", "Corner", "Cross", "Foul",
                       "Free Kick", "Free kick cross", "Free kick shot", "Goal kick", "Goalkeeper leaving line",
                       "Ground attacking duel", "Ground defending duel", "Ground loose ball duel", "Hand foul", "Hand pass",
                       "Head pass", "High pass", "Late card foul", "Launch", "Out of game foul", "Penalty", "Protest",
                       "Reflexes", "Save attempt", "Shot", "Simple pass", "Simulation", "Smart pass", "Throw in",
                       "Time lost foul", "Touch", "Violent Foul", "Whistle"],
}

GROUP_OF = {"GK": "GK", "deep/halfL": "CB", "deep/centre": "CB", "deep/halfR": "CB",
            "deep/wideL": "FB", "deep/wideR": "FB", "backmid/wideL": "FB", "backmid/wideR": "FB",
            "backmid/halfL": "DM", "backmid/centre": "DM", "backmid/halfR": "DM",
            "mid/halfL": "CM", "mid/centre": "CM", "mid/halfR": "CM",
            "mid/wideL": "WIDE", "mid/wideR": "WIDE", "front/wideL": "WIDE", "front/wideR": "WIDE",
            "front/halfL": "FW", "front/centre": "FW", "front/halfR": "FW"}

GROUPS = ["CM", "GK", "CB", "FB", "DM", "WIDE", "FW"]  # index 7: no position summary in earlier matches
