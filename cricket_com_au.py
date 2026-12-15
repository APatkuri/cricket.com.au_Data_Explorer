import pandas as pd
import requests
from datetime import date, datetime, timedelta, timezone
import os
import ast
import glob
import json
import re
from concurrent.futures import ThreadPoolExecutor
from functools import partial

FIXTURES_FILE_PATTERN = './cricket.com.au_2009_{year}.csv'
NO_DATA_FILE_NAME = 'no_data_matches.json'
# A completed match with no ball-by-ball data is only recorded as having none once it
# is this old, in case cricket.com.au publishes the commentary late.
NO_DATA_MIN_AGE = timedelta(days=7)


# gameTypeId and folder for each format. The folder is the API's gameType in lower case
# (without brackets), which is how the explorer finds a match's file.
FORMAT_MAP = {
    'test': (1, 'test'),
    'odi': (2, 'odi'),
    't20 international': (3, 't20 international'),
    't20 domestic': (6, 't20 domestic'),
    'domestic the hundred': (24, 'domestic the hundred'),
    'first class domestic': (4, 'first class domestic'),
    'non accredited odi': (8, 'non accredited odi'),
    'non accredited t20': (9, 'non accredited t20'),
    'non accredited test': (7, 'non accredited test'),
    'one day domestic': (5, 'one day domestic'),
    'youth test': (33, 'youth test'),
    'youth odi': (27, 'youth odi'),
    'youth one day non-official': (28, 'youth one day non-official'),
    'youth t20': (29, 'youth t20'),
    "women's competitive twenty20": (41, "women's competitive twenty20"),
}


def latest_fixtures_file():
    """Return the path of the newest cricket.com.au_2009_<year>.csv, or None if there is none."""
    files = []
    for path in glob.glob(FIXTURES_FILE_PATTERN.format(year='*')):
        match = re.search(r'_2009_(\d{4})\.csv$', path)
        if match:
            files.append((int(match.group(1)), path))
    return max(files)[1] if files else None


def preprocess(data):
    """Flatten one innings of the comments API response into one row per ball, oldest first.

    Returns an empty DataFrame when the response has no innings or no balls.
    """
    if not data.get('inning'):
        return pd.DataFrame()

    df = pd.json_normalize(data['inning'], 'overs',
                         ['id', 'fixtureId', 'inningNumber', 'battingTeamId', 'bowlingTeamId'],
                         record_prefix='over_')

    if len(df) == 0:
        return pd.DataFrame()

    # The API lists overs newest first. Older matches end with an "over 0" entry that only
    # holds start-of-innings comments; drop it by number, not by position, since newer
    # matches don't have it and dropping the last row would lose over 1.
    df = df[df['over_overNumber'] != 0]
    df = df[df['over_balls'].apply(lambda balls: isinstance(balls, list) and len(balls) > 0)]
    if len(df) == 0:
        return pd.DataFrame()

    df = df.explode('over_balls', ignore_index=True)
    df1 = pd.json_normalize(df['over_balls'])
    df1 = df1.rename(columns={'id': 'ball_id'})  # Avoid clashing with the innings id
    df = pd.concat([df.drop(columns=['over_balls']), df1], axis=1)
    df = df.iloc[::-1].reset_index(drop=True)
    return df.drop(columns=['comments'], errors='ignore')

def fetch_innings_data(matchid, inning):
    """Fetch one innings of ball-by-ball data.

    Returns an empty DataFrame when the API says the innings has no data, and None when
    the request or parsing fails, so the caller can retry the match on a later run.
    """
    try:
        url = f"https://apiv2.cricket.com.au/web/views/comments?fixtureId={matchid}&inningNumber={inning}&commentType=&overLimit=499&jsconfig=eccn%3Atrue&format=json"
        response = requests.get(url, timeout=100)
        response.raise_for_status()
        data = response.json()
        if data.get('responseError'):
            print(f"Error match{matchid} inning{inning}: API returned responseError={data['responseError']!r}")
            return None
        return preprocess(data)
    except Exception as e:  # network, HTTP, JSON or parsing error
        print(f"Error match{matchid} inning{inning}: {e}")
        return None

def main_func(matchid, player_dict, team_dict, comp_dict, match_comp_data):
    """Fetch and label all innings of a match.

    Returns None if any innings failed to download, so a partial match is never saved.
    Returns an empty DataFrame if the API has no ball-by-ball data for the match.
    """
    # Fetch the innings in parallel (3 and 4 are super overs in limited-overs matches)
    with ThreadPoolExecutor(max_workers=2) as executor:
        dfs = list(executor.map(partial(fetch_innings_data, matchid), range(1,5)))

    if any(df is None for df in dfs):
        print(f"Incomplete data for match {matchid}, will retry on the next run")
        return None

    comms_df = pd.concat(dfs, ignore_index=True)

    if comms_df.empty:
        return comms_df

    print(f"Processing match: {matchid}")

    # Add all mappings in one go
    name_mappings = {
        'bowlerPlayerId': ('bowlerPlayerName', player_dict),
        'battingPlayerId': ('battingPlayerName', player_dict),
        'nonStrikeBattingPlayerId': ('nonStrikeBattingPlayerName', player_dict),
        'dismissalPlayerId': ('dismissalPlayerName', player_dict),
        'battingTeamId': ('battingTeamName', team_dict),
        'bowlingTeamId': ('bowlingTeamName', team_dict),
        'fixtureId': ('fixtureName', comp_dict),
    }

    for id_col, (name_col, mapping_dict) in name_mappings.items():
        if id_col in comms_df.columns:
            try:
                comms_df.insert(comms_df.columns.get_loc(id_col) + 1,
                              name_col,
                              comms_df[id_col].map(mapping_dict))
            except Exception as e:
                print(f"Error mapping {id_col} to {name_col}: {e}")
                comms_df[name_col] = None

    # 'id' is the innings id, so the match name has to be looked up by fixture id.
    # It stays right after 'id' to keep the column order of existing files.
    if 'id' in comms_df.columns and 'fixtureId' in comms_df.columns:
        comms_df.insert(comms_df.columns.get_loc('id') + 1,
                        'matchName',
                        comms_df['fixtureId'].map(match_comp_data))

    return comms_df

def expand_df_columns(col_names, df):
    df_final = df.copy()
    
    for col in col_names:
        if col not in df_final.columns:
            continue
            
        # Convert string representations to dicts
        df_final[col] = df_final[col].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) and x.strip().lower() != 'nan' and x.strip() != '' else x
        )
        
        valid_items = [item for item in df_final[col].dropna() if item is not None]
        if not valid_items or not isinstance(valid_items[0], dict):
            continue
            
        # Normalize dictionary column
        df_temp = pd.json_normalize(df_final[col].dropna()).add_prefix(f"{col}_")
        non_null_indices = df_final[col].notna()
        df_temp.index = df_final.index[non_null_indices]
        
        # Merge normalized data
        df_final = df_final.drop(col, axis=1)
        for new_col in df_temp.columns:
            df_final[new_col] = pd.NA
            df_final.loc[df_temp.index, new_col] = df_temp[new_col]
    
    return df_final

def fetch_year_data(year, is_completed, is_women_match):
    """Fetch one year's fixtures for one completed/gender combination, or None if the request fails."""
    url = f"https://apiv2.cricket.com.au/web/fixtures/yearfilter?isWomenMatch={is_women_match}&isCompleted={is_completed}&year={year}&limit=999&isInningInclude=true&jsconfig=eccn%3Atrue&format=json"
    try:
        response = requests.get(url, timeout=100)
        response.raise_for_status()
        fixtures = response.json().get('fixtures', [])
        if len(fixtures) >= 999:
            print(f"Warning: year {year}, isCompleted={is_completed}, isWomenMatch={is_women_match} "
                  f"hit the 999-fixture limit, some fixtures may be missing")
        return fixtures
    except Exception as e:
        print(f"Error fetching data for year {year}, isCompleted={is_completed}: {e}")
        return None

def sched_func():
    """Refresh the fixture list and save it as cricket.com.au_2009_<current year>.csv.

    Fixtures from the previous, current and next year are downloaded again; older ones
    are kept from the newest existing file. Refetching the previous year lets matches
    from late December get their final state after the new year begins.
    """
    current_year = date.today().year
    file_name = FIXTURES_FILE_PATTERN.format(year=current_year)
    first_year = current_year - 1

    # Load existing data, from last year's file if this year's doesn't exist yet
    source_file = file_name if os.path.exists(file_name) else latest_fixtures_file()
    if source_file:
        old_df = pd.read_csv(source_file, low_memory=False)
        old_df['year'] = pd.to_datetime(old_df['startDateTime']).dt.year
    else:
        old_df = pd.DataFrame()

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = []
        for year in range(first_year, current_year+2):
            for is_completed in ["true", "false"]:
                for is_women_match in ["true", "false"]:
                    futures.append(executor.submit(fetch_year_data, year, is_completed, is_women_match))

        results = [future.result() for future in futures]

    year_data = [fixture for result in results if result for fixture in result]

    # If every request worked, the refetched years replace the old rows for those years.
    # If any failed, keep all old rows so a failed request can't remove fixtures; the
    # rows that did download still replace their old versions below.
    if not old_df.empty and all(result is not None for result in results):
        old_df = old_df[old_df['year'] < first_year]

    if year_data:
        year_data.sort(key=lambda x: x.get("startDateTime", ""))
        year_df = pd.DataFrame(year_data)
        
        if 'startDateTime' in year_df.columns:
            year_df['year'] = pd.to_datetime(year_df['startDateTime']).dt.year
            year_df = expand_df_columns(['competition', 'homeTeam', 'awayTeam', 'venue', 'innings'], year_df)
            
            # Combine historical data with new data
            final_df = pd.concat([old_df, year_df], ignore_index=True)
            final_df.drop_duplicates(subset=['id'], keep='last', inplace=True)
            final_df.to_csv(file_name, index=False)
            return final_df
    
    return old_df

def player_data():
    try:
        response = requests.get("https://apiv2.cricket.com.au/web/players/list?isActive=&&jsconfig=eccn%3Atrue&format=json", timeout=100)
        # pd.DataFrame(response.json()['players']).to_csv("./players.csv", index=False)
        players_df = pd.DataFrame(response.json()['players'])
        players_df = players_df.sort_values(by='id')
        players_df.to_csv("./players.csv", index=False)
    except Exception as e:
        print(f"Error fetching player data: {e}")

def load_json_ids(path):
    """Read a JSON list of match ids, or return an empty set if the file is missing or unreadable."""
    if not os.path.exists(path):
        return set()
    try:
        with open(path, 'r') as f:
            return {int(i) for i in (json.load(f) or [])}
    except (json.JSONDecodeError, TypeError, ValueError):
        print(f"Error decoding JSON from {path}. File may be corrupted.")
        return set()

def save_json_ids(path, ids):
    """Write match ids as a sorted JSON list, so the file only changes when the ids do."""
    with open(path, 'w') as f:
        json.dump(sorted(int(i) for i in ids), f)

def process_match_batch(matches, player_dict, team_dict, comp_dict, match_comp_dict, format_dir, year_df):
    """Download and save a batch of matches.

    Batches run in parallel, so this doesn't write any shared file. It returns the ids
    that are still in progress ('live'), were saved complete ('done'), have no
    ball-by-ball data ('no_data') or failed ('failed'), for the caller to record.
    """
    result = {'live': set(), 'done': set(), 'no_data': set(), 'failed': set()}
    for match_id in matches:
        try:
            match_row = year_df[year_df['id'] == match_id]
            if match_row.empty:
                print(f"Match {match_id} not found in the fixture list, skipping")
                result['failed'].add(match_id)
                continue
            row = match_row.iloc[0]
            in_progress = bool(row['isLive'] == True or row['gameStatusId'] == 'Stumps')

            match_df = main_func(match_id, player_dict, team_dict, comp_dict, match_comp_dict)
            if match_df is None:
                result['failed'].add(match_id)
            elif match_df.empty:
                # A match in progress may simply not have started yet; keep tracking it
                result['live' if in_progress else 'no_data'].add(match_id)
            else:
                match_df.to_csv(os.path.join(format_dir, f"{match_id}.csv"), index=False)
                if in_progress:
                    result['live'].add(match_id)
                    print(f"Saved partial data for match {match_id}, still in progress")
                else:
                    result['done'].add(match_id)
                    print(f"Processed and saved match {match_id} successfully")
        except Exception as e:
            print(f"Error processing match {match_id}: {e}")
            result['failed'].add(match_id)
    return result

def select_matches(year_df, game_type_id, is_womens, saved_ids, live_ids, no_data_ids):
    """Return the ids of the matches to download for one format and gender.

    - matches in progress (live or at stumps), to refresh their partial data
    - matches tracked as live on an earlier run that have since finished, for a final update
    - completed matches with no saved file, unless the API has already shown they have no
      data. A match that fails to download is retried on every run until it succeeds.
    """
    in_format = year_df[
        (year_df['gameTypeId'] == game_type_id) &
        (year_df['year'] >= 2018) &
        (year_df['isWomensMatch'] == is_womens)
    ]
    in_progress = (in_format['isLive'] == True) | (in_format['gameStatusId'] == 'Stumps')
    unsaved = (in_format['isCompleted'] == True) & ~in_format['id'].isin(saved_ids | no_data_ids)
    finished_live = year_df[(year_df['isCompleted'] == True) & year_df['id'].isin(live_ids)]

    ids = list(in_format.loc[in_progress | unsaved, 'id']) + list(finished_live['id'])
    return list(dict.fromkeys(int(i) for i in ids))

def build_lookups(year_df):
    """Return the id-to-name dicts main_func needs: players, teams, competitions and match names."""
    try:
        players_df = pd.read_csv('./players.csv', low_memory=False)
        player_dict = dict(zip(players_df['id'], players_df['displayName']))
    except Exception as e:
        print(f"Error loading player data: {e}")
        player_dict = {}

    temp_year_df = year_df.dropna(subset=['homeTeam_id', 'awayTeam_id'])
    team_dict = {**dict(zip(temp_year_df['homeTeam_id'], temp_year_df['homeTeam_name'])),
                 **dict(zip(temp_year_df['awayTeam_id'], temp_year_df['awayTeam_name']))}

    comp_dict = dict(zip(year_df['id'], year_df['competition_name'])) if 'competition_name' in year_df.columns else {}
    match_comp_dict = dict(zip(year_df['id'], year_df['name'])) if 'name' in year_df.columns else {}
    return player_dict, team_dict, comp_dict, match_comp_dict

def main(format_type=None):
    """Update the fixture list and players, then download new ball-by-ball data.

    format_type limits the run to one key of FORMAT_MAP; by default all formats run.
    """
    if format_type and format_type not in FORMAT_MAP:
        print(f"Unknown format '{format_type}'. Expected one of: {', '.join(FORMAT_MAP)}")
        return

    player_data()
    year_df = sched_func()
    
    if year_df is None or year_df.empty:
        print("Failed to retrieve schedule data, attempting to load from file")
        file_name = latest_fixtures_file()
        if file_name:
            year_df = pd.read_csv(file_name, low_memory=False)
            year_df['year'] = pd.to_datetime(year_df['startDateTime']).dt.year
        else:
            print("Error: Could not load schedule data")
            return

    player_dict, team_dict, comp_dict, match_comp_dict = build_lookups(year_df)

    base_dir = "./processed_matches"
    os.makedirs(base_dir, exist_ok=True)

    # Last time each format/gender finished a run with no failed downloads (informational)
    format_updates_file = os.path.join(base_dir, 'format_updates.json')
    format_updates = {}
    if os.path.exists(format_updates_file):
        with open(format_updates_file, 'r') as f:
            format_updates = json.load(f)

    formats_to_process = [FORMAT_MAP[format_type]] if format_type else FORMAT_MAP.values()
    
    for game_type_id, format_name in formats_to_process:
        for is_womens in [True, False]:
            gender = 'women' if is_womens else 'men'
            format_dir = os.path.join(base_dir, format_name, gender)
            os.makedirs(format_dir, exist_ok=True)
            format_key = f"{format_name}_{gender}"

            live_matches_file = os.path.join(format_dir, 'live_matches.json')
            no_data_file = os.path.join(format_dir, NO_DATA_FILE_NAME)
            live_ids = load_json_ids(live_matches_file)
            no_data_ids = load_json_ids(no_data_file)
            saved_ids = {int(name[:-4]) for name in os.listdir(format_dir) if re.fullmatch(r'\d+\.csv', name)}

            print(f"Processing {format_name} for {gender}")

            match_ids = select_matches(year_df, game_type_id, is_womens, saved_ids, live_ids, no_data_ids)
            if not match_ids:
                print(f"No new or live matches found for {format_name} {gender}")
                continue
                
            print(f"Found {len(match_ids)} matches to process")
            
            # Process matches in parallel batches
            batch_size = 10
            match_batches = [match_ids[i:i+batch_size] for i in range(0, len(match_ids), batch_size)]
            
            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = [executor.submit(process_match_batch, batch,
                                           player_dict, team_dict, comp_dict,
                                           match_comp_dict, format_dir, year_df)
                           for batch in match_batches]
                results = [future.result() for future in futures]

            live_now, done, no_data, failed = (set().union(*(r[key] for r in results))
                                               for key in ('live', 'done', 'no_data', 'failed'))

            # Matches that finished, or turned out to have no data, stop being tracked as live.
            # Failed ones stay tracked, so they still get their final update on a later run.
            new_live_ids = (live_ids - done - no_data) | live_now
            if new_live_ids != live_ids or not os.path.exists(live_matches_file):
                save_json_ids(live_matches_file, new_live_ids)

            # Only record "no data" once a match is old enough that its commentary
            # won't still be published; younger ones are simply tried again next run.
            cutoff = datetime.now(timezone.utc) - NO_DATA_MIN_AGE
            start_times = year_df[year_df['id'].isin(no_data)].set_index('id')['startDateTime']
            confirmed_no_data = {int(i) for i, start in start_times.items()
                                 if pd.to_datetime(start, utc=True) < cutoff}
            if confirmed_no_data - no_data_ids:
                save_json_ids(no_data_file, no_data_ids | confirmed_no_data)
                print(f"{len(confirmed_no_data - no_data_ids)} completed matches have no ball-by-ball data")

            if failed:
                print(f"{len(failed)} matches failed and will be retried on the next run: {sorted(failed)}")
            else:
                format_updates[format_key] = datetime.now(timezone.utc).isoformat()
                with open(format_updates_file, 'w') as f:
                    json.dump(format_updates, f)
            
            print(f"Completed processing all matches for {format_name} {gender}")

if __name__ == "__main__":
    main()
