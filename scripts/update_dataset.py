#!/usr/bin/env python3
"""
update_dataset.py
-----------------
Script incrementale per aggiungere le nuove gare al dataset F1 esistente
con supporto nativo per le gare SPRINT (sabato) e zero data leakage.

Logica:
1. Fa un backup preventivo del file CSV se non già esistente.
2. Legge f1_dataset_2018_hungary_2026.csv e trova l'ultimo Round dell'anno corrente.
3. Ricostruisce lo stato del campionato (punti gara + punti sprint) fino a quel round.
4. Per ogni nuovo round disputato:
   a. Se presente una Sprint nel weekend, somma i punti sprint del sabato a season_points.
   b. Calcola i tempi di qualifica (delta_to_pole).
   c. Calcola standings_before_race (classifica pre-gara di domenica, zero leakage).
   d. Somma i punti del Gran Premio domenicale per i round successivi.
5. Appende le nuove righe e risalva il CSV mantenendo formato e colonne identiche.
"""

import os
import shutil
import time
from datetime import datetime
import pandas as pd
import numpy as np
import fastf1
from fastf1.ergast import Ergast

CACHE_DIR = 'cache'
DATASET_PATH = 'data/f1_dataset_2018_hungary_2026.csv'
BACKUP_PATH = 'data/f1_dataset_2018_hungary_2026.csv.bak'
REQUEST_DELAY_SECONDS = 1.0
MAX_RETRIES = 5

EXPECTED_COLUMNS = [
    'driverId', 'driverCode', 'givenName', 'familyName',
    'constructorId', 'constructorName', 'grid', 'race_points',
    'status', 'finish_position', 'is_race_winner', 'delta_to_pole',
    'championship_points', 'championship_position', 'season_wins_before_race',
    'Year', 'Round', 'EventName', 'EventDate'
]

fastf1.Cache.enable_cache(CACHE_DIR)
ergast = Ergast()


def has_content(response):
    return bool(getattr(response, 'content', None)) and len(response.content) > 0


def ergast_call(method_name, **kwargs):
    method = getattr(ergast, method_name)
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            time.sleep(REQUEST_DELAY_SECONDS)
            return method(**kwargs)
        except Exception as exc:
            message = str(exc)
            if 'Too Many Requests' not in message or attempt == MAX_RETRIES:
                raise
            wait_seconds = 20 * attempt
            print(f"  [Rate limit Ergast] attendo {wait_seconds}s e riprovo ({attempt}/{MAX_RETRIES})...")
            time.sleep(wait_seconds)


def qualifying_delta_to_pole(year, round_number):
    try:
        qual_res = ergast_call('get_qualifying_results', season=year, round=round_number)
    except Exception as exc:
        print(f"  Qualifiche non disponibili per {year} R{round_number}: {exc}")
        return pd.DataFrame(columns=['driverId', 'delta_to_pole'])

    if not has_content(qual_res):
        return pd.DataFrame(columns=['driverId', 'delta_to_pole'])

    results_q = qual_res.content[0]
    q_times = []
    for q_col in ['Q1', 'Q2', 'Q3']:
        if q_col in results_q.columns:
            q_times.append(pd.to_timedelta(results_q[q_col], errors='coerce').dt.total_seconds())

    if not q_times:
        return pd.DataFrame(columns=['driverId', 'delta_to_pole'])

    q_df = pd.concat(q_times, axis=1)
    pole_time = q_df.min().min()
    driver_best = q_df.min(axis=1)

    return pd.DataFrame({
        'driverId': results_q['driverId'],
        'delta_to_pole': driver_best - pole_time,
    })


def standings_before_race(driver_ids, season_points, season_wins):
    ordered = sorted(season_points, key=lambda d: (-season_points[d], -season_wins.get(d, 0), d))
    positions = {driver: idx + 1 for idx, driver in enumerate(ordered)}
    return pd.DataFrame({
        'driverId': driver_ids,
        'championship_points': [season_points.get(d, 0.0) for d in driver_ids],
        'championship_position': [positions.get(d, 99) for d in driver_ids],
        'season_wins_before_race': [season_wins.get(d, 0) for d in driver_ids],
    })


def main():
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"File non trovato: {DATASET_PATH}")

    # 1. Backup di sicurezza
    if not os.path.exists(BACKUP_PATH):
        print(f"Creazione backup: {BACKUP_PATH}...")
        shutil.copy2(DATASET_PATH, BACKUP_PATH)
    else:
        print(f"Backup già presente: {BACKUP_PATH}")

    # 2. Caricamento dataset esistente
    df = pd.read_csv(DATASET_PATH)
    print(f"Dataset attuale: {len(df)} righe.")
    
    current_year = int(df['Year'].max())
    df_current_year = df[df['Year'] == current_year]
    last_round = int(df_current_year['Round'].max())
    print(f"Ultimo anno rilevato: {current_year}, Ultimo round: {last_round}")

    # Ricostruzione stato campionato all'uscita di last_round:
    # punti gara domenicali
    season_points = df_current_year.groupby('driverId')['race_points'].sum().to_dict()
    season_wins = df_current_year.groupby('driverId')['is_race_winner'].sum().to_dict()

    # punti sprint per tutti i round fino a last_round
    print("Verifica punti sprint storici della stagione...")
    for r in range(1, last_round + 1):
        try:
            sprint_res = ergast_call('get_sprint_results', season=current_year, round=r)
            if has_content(sprint_res):
                for _, s_row in sprint_res.content[0].iterrows():
                    d = s_row['driverId']
                    season_points[d] = season_points.get(d, 0.0) + float(s_row['points'])
        except Exception:
            pass

    # 3. Controllo calendario per nuove gare
    print(f"\nVerifica calendario {current_year} per nuovi round > {last_round}...")
    schedule = fastf1.get_event_schedule(current_year, include_testing=False)
    schedule = schedule[schedule['RoundNumber'] > last_round].copy()

    if schedule.empty:
        print(f"Nessuna nuova gara programmata oltre il Round {last_round}.")
        return

    new_race_data = []

    for _, event in schedule.iterrows():
        round_number = int(event['RoundNumber'])
        event_name = event['EventName']
        event_date = pd.to_datetime(event['EventDate']).date()
        event_format = event.get('EventFormat', 'conventional')
        
        print(f"\nVerifica: [{current_year} R{round_number}] {event_name} ({event_date}) - Format: {event_format}")

        try:
            race_res = ergast_call('get_race_results', season=current_year, round=round_number)
        except Exception as exc:
            print(f"  Errore API per R{round_number}: {exc}")
            break

        if not has_content(race_res):
            print(f"  Risultati non ancora disponibili per R{round_number} (gara non ancora disputata). Termino ricerca.")
            break

        print(f"  -> Risultati di gara trovati!")

        # 4a. Se il weekend include la Sprint (sabato), recuperiamo i risultati sprint prima del GP
        if 'sprint' in event_format.lower():
            try:
                sprint_res = ergast_call('get_sprint_results', season=current_year, round=round_number)
                if has_content(sprint_res):
                    print(f"  -> Risultati Sprint trovati! Aggiorno punti del sabato...")
                    for _, s_row in sprint_res.content[0].iterrows():
                        d = s_row['driverId']
                        season_points[d] = season_points.get(d, 0.0) + float(s_row['points'])
            except Exception as e_sp:
                print(f"  Info Sprint: {e_sp}")

        results_r = race_res.content[0].copy()

        race_data = results_r[[
            'driverId', 'driverCode', 'givenName', 'familyName',
            'constructorId', 'constructorName', 'grid', 'position', 'points', 'status'
        ]].copy()

        race_data['finish_position'] = pd.to_numeric(race_data['position'], errors='coerce')
        race_data['is_race_winner'] = (race_data['finish_position'] == 1).astype(int)
        race_data = race_data.drop(columns=['position']).rename(columns={'points': 'race_points'})

        # Calcolo distacco dalla pole in qualifica
        qual_data = qualifying_delta_to_pole(current_year, round_number)
        race_data = race_data.merge(qual_data, on='driverId', how='left')

        # Calcolo classifica pre-gara di domenica (zero data leakage)
        standings_df = standings_before_race(race_data['driverId'], season_points, season_wins)
        race_data = race_data.merge(standings_df, on='driverId', how='left')
        race_data['championship_points'] = pd.to_numeric(race_data['championship_points'], errors='coerce').fillna(0.0)
        race_data['championship_position'] = pd.to_numeric(race_data['championship_position'], errors='coerce').fillna(99).astype(int)
        race_data['season_wins_before_race'] = pd.to_numeric(race_data['season_wins_before_race'], errors='coerce').fillna(0).astype(int)

        race_data['Year'] = current_year
        race_data['Round'] = round_number
        race_data['EventName'] = event_name
        race_data['EventDate'] = event_date.isoformat()

        # Riordina colonne
        race_data = race_data[EXPECTED_COLUMNS]
        new_race_data.append(race_data)

        # Aggiorna montepremi con i punti della domenica per le gare future
        for _, row in race_data.iterrows():
            d = row['driverId']
            season_points[d] = season_points.get(d, 0.0) + float(row['race_points'])
            season_wins[d] = season_wins.get(d, 0) + int(row['is_race_winner'])

    if not new_race_data:
        print("\nNessun nuovo round da aggiungere.")
        return

    # 5. Concatenazione e salvataggio
    new_df = pd.concat(new_race_data, ignore_index=True)
    updated_df = pd.concat([df, new_df], ignore_index=True)
    updated_df = updated_df.sort_values(['Year', 'Round', 'finish_position']).reset_index(drop=True)
    updated_df = updated_df[EXPECTED_COLUMNS]

    # Salvataggio
    updated_df.to_csv(DATASET_PATH, index=False)
    print(f"\n========================================================")
    print(f"Aggiornamento completato con successo!")
    print(f"Aggiunte {len(new_df)} nuove righe ({new_df['Round'].nunique()} gare).")
    print(f"Totale righe dataset: {len(updated_df)}.")
    print(f"Nuovo ultimo round registrato: {updated_df.iloc[-1]['Year']} R{updated_df.iloc[-1]['Round']} - {updated_df.iloc[-1]['EventName']}")
    print(f"========================================================")


if __name__ == '__main__':
    main()
