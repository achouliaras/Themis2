import numpy as np
import os, re
import pandas as pd

class CustomSampling:
    def __init__(self, traj_ids, **kwargs):
        self.preferences_csv = kwargs.get("preferences_csv", "preferences_raw.csv")
        self.curr_iter = kwargs.get("curr_iter", 0)
        self.round_number = kwargs.get("round_number", 0)

        pattern = re.compile(r"^traj(\d{2})_(\d{2})_(\d{2})$")

        # 1. Parse into a flat list of rows
        rows = []
        for filename in traj_ids:
            match = pattern.match(filename)
            if match:
                rows.append({
                    "run_id": int(match.group(1)),
                    "env_id": int(match.group(2)),
                    "try_id": int(match.group(3)),
                    "filename": filename
                })

        # 2. Convert to DataFrame
        self.traj_df = pd.DataFrame(rows)

    def _get_episode_length(self, input_dir: str, traj_id: str, length_cache: dict) -> int:
        """
        Gets the number of steps of an episode from its saved trajectory (traj_data/<traj_id>.npz, next to the
        video folder). Not the video's frame count: a terminated episode's video has an extra black end frame.
        Uses a cache dictionary to ensure we only read each file from the disk once.
        """
        # Return instantly if we already checked this episode
        if traj_id in length_cache:
            return length_cache[traj_id]

        filepath = os.path.join(os.path.dirname(os.path.normpath(input_dir)), "traj_data", f"{traj_id}.npz")

        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Heuristic failed: Trajectory file not found at {filepath}")

        with np.load(filepath) as data:
            step_count = len(data["actions"])

        # Save to cache before returning
        length_cache[traj_id] = step_count
        return step_count

    def list_pairs(self, symmetric: bool = True, difference_threshold: int = 0) -> pd.DataFrame:
        """
        Every pair of videos of the same agent seed and env seed in traj_df (which needs its 'length' column), both
        orders when symmetric, and its label by length. Writes nothing.
        """
        pairs_df = pd.merge(
            self.traj_df[['run_id', 'env_id', 'filename', 'length']], 
            self.traj_df[['run_id', 'env_id', 'filename', 'length']], 
            on=['run_id', 'env_id'], 
            suffixes=('_x', '_y')
        )
        if symmetric:
            pairs_df = pairs_df[pairs_df['filename_x'] != pairs_df['filename_y']].copy()
        else:
            pairs_df = pairs_df[pairs_df['filename_x'] < pairs_df['filename_y']].copy()

        pairs_df.rename(columns={
            'filename_x': 'VideoA', 
            'filename_y': 'VideoB',
            'length_x': 'VideoAlen',
            'length_y': 'VideoBlen'}, inplace=True)
        pairs_df.reset_index(drop=True, inplace=True)

        # "Left" if Video X (A) is shorter than Video Y (B) by more than difference_threshold steps
        # "Right" if Video Y (B) is shorter than Video X (A) by more than difference_threshold steps
        diff = pairs_df['VideoAlen'] - pairs_df['VideoBlen']
        cond_right =  diff > difference_threshold
        cond_left = diff < -difference_threshold

        # Assign the conditions to their corresponding outputs
        conditions = [cond_left, cond_right]
        choices = ['Left', 'Right']

        # Create the column. If neither condition is met, fill with pandas' native missing value (pd.NA)
        pairs_df['label'] = np.select(conditions, choices, default=pd.NA)
        return pairs_df

    def get_all_pairs(self, input_dir: str, traj_ids: list, new_episodes: list, *args, **kwargs) -> np.ndarray:
        """
        Exhaustive round-robin sampling among videos of the same agent seed and env seed
        """
        episode_length_cache = {}  # Cache to prevent duplicate disk reads
        self.traj_df['length'] = self.traj_df['filename'].apply(
            lambda f: self._get_episode_length(input_dir, f, episode_length_cache)
        )

        #  Manage
        symmetric = kwargs.get("symmetric", True)
        print(f"Generating all pairs with symmetric={symmetric}")
        pairs_df = self.list_pairs(symmetric)

        # Filter the DataFrame to only include rows with a valid label
        trivial_preferences = pairs_df.dropna(subset=['label']).copy()
        valid_pairs = pairs_df[pd.isna(pairs_df['label'])].copy()
        pairs_to_gen = sorted(list(set(tuple([row.VideoA, row.VideoB]) for _, row in valid_pairs.iterrows())))

        # Write to preference CSV in one bulk operation using Pandas
        if not trivial_preferences.empty:
            # If you need to add your 'iteration' and 'round' columns before saving:
            trivial_preferences['filename'] = trivial_preferences['VideoA'] + "__" + trivial_preferences['VideoB'] + ".mp4"
            trivial_preferences['iteration'] = self.curr_iter
            trivial_preferences['round'] = 0
            
            # You can specify exactly which columns to export to match your old format
            columns_to_export = ['filename', 'label', 'iteration', 'round']
            
            trivial_preferences.to_csv(
                self.preferences_csv, 
                columns=columns_to_export, # Only export specific columns
                index=False                # Prevents Pandas from writing row numbers
            )

        # Count the total and skipped pairs using Pandas' built-in methods
        total_count = len(pairs_df)
        tolabel_count = len(valid_pairs)
        skipped_count = len(trivial_preferences)
        
        # Print length statistics
        # print(self.traj_df['length'].value_counts(bins=20).sort_index())
        # pair_diffs = (valid_pairs['VideoAlen'] - valid_pairs['VideoBlen']).abs()

        # print("--- Distribution of Frame Differences Between Video A and B ---")
        # # Sorting by index shows 0 frame difference, 1 frame difference, 2 frames, etc.
        # print(pair_diffs.value_counts().sort_index().head(15))

        # # Length frequency in the valid pairs
        # print("--- Distribution of Video Lengths in Valid Pairs ---")
        # print(valid_pairs['VideoAlen'].value_counts().sort_index())

        if total_count > 0:
            print(f"Percentage of pairs skipped (clear winner): {skipped_count}/{total_count} = {(skipped_count/total_count)*100:.2f}%")
            print(f"Percentage of pairs to label (close calls): {tolabel_count}/{total_count} = {(tolabel_count/total_count)*100:.2f}%")
        else:
            print("No pairs generated. Check if traj_ids are correct and if videos exist in the input directory.")

        return pairs_to_gen