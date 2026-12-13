import numpy as np
import pandas as pd
import os
from pydub import AudioSegment


def label_windows(start_window_array, end_window_array, file_annotations, window_error, sound_bite_length, include_partials):
    """
    start_window_array, end_window_array: 1D arrays with the window bounds (ms) of ONE sound file
    file_annotations: the annotation rows of that same file

    Returns two arrays (window_index, annotation_index).
    """
    # annotation bounds in ms, shape (1, number_of_annotations)
    start_vocal = (file_annotations['Begin Time (s)'].to_numpy() * 1000)[None, :]
    end_vocal = (file_annotations['End Time (s)'].to_numpy() * 1000)[None, :]

    # window bounds in ms, shape (number_of_windows, 1)
    start_window = start_window_array[:, None]
    end_window = end_window_array[:, None]

    contained = (
        (start_vocal >= start_window - window_error) &
        (end_vocal <= end_window + window_error)
    )

    if include_partials:
        is_long = (end_vocal - start_vocal) > sound_bite_length

        # 2nd: starts near window start, extends past window end
        starts_near_start = (
            (np.abs(start_vocal - start_window) <= window_error) &
            (end_vocal >= end_window)
        )

        # 3rd: starts before window, ends near window end
        ends_near_end = (
            (start_vocal <= start_window) &
            (np.abs(end_vocal - end_window) <= window_error)
        )

        # 4th: covers the window on both sides
        spans = (start_vocal <= start_window) & (end_vocal >= end_window)

        mask = contained | (is_long & (starts_near_start | ends_near_end | spans))
    else:
        mask = contained

    window_index, annotation_index = np.nonzero(mask)

    return window_index, annotation_index


def split_sound_data(folder_name, sound_bite_length=100, sound_bite_overlap=0.5, window_error=5, include_partials=False):
    file_names_male = df_full[df_full['sex'] == 'male']['file_name'].value_counts().index.to_list()
    file_names = df_full['file_name'].value_counts().index.to_list()

    list_of_dfs = []

    # iterate through all large audio files
    for each_file in file_names:
        if each_file in file_names_male:
            full_file_path = 'c:/Users/minyk/Desktop/dokuments/masters/Wavs_Transcs/USV basel males/' + each_file + '.wav'
        else:
            full_file_path = 'c:/Users/minyk/Desktop/dokuments/masters/Wavs_Transcs/USV basel females/' + each_file + '.wav'

        sound = AudioSegment.from_file(full_file_path)
        list_of_lists = []

        step_length = int(sound_bite_length - (sound_bite_length * sound_bite_overlap))

        print('Processing:', each_file)

        # iterate through a specific sound file
        for x in range(0, len(sound), step_length):
            if x + sound_bite_length > len(sound):
                break
            start = x
            stop = x + sound_bite_length
            os.makedirs(f'{folder_name}/{each_file}', exist_ok=True)
            path_text = f'{folder_name}/{each_file}/{each_file}_{x}.wav'

            vocalization_segment = sound[start:stop]
            vocalization_segment.export(path_text, format="wav")

            list_of_lists.append([start, stop, path_text, each_file])


        df = pd.DataFrame(list_of_lists).rename(columns={
            0: 'start',
            1: 'end',
            2: 'path_text',
            3: 'file_name'
        })

        # find if the window/soundbite is annotated
        file_annotations = df_full[df_full['file_name'] == each_file][['Begin Time (s)', 'End Time (s)', 'Annotation', 'file_name', 'Selection', 'sex', 'test']].reset_index(drop=True)

        # label_windows returns which window matches which annotation
        window_index, annotation_index = label_windows(
            df['start'].to_numpy(),
            df['end'].to_numpy(),
            file_annotations,
            window_error,
            sound_bite_length,
            include_partials
        )

        # filtering the windows
        df_merged = file_annotations.iloc[annotation_index].reset_index(drop=True)
        df_merged['start'] = df['start'].to_numpy()[window_index]

        df = df.merge(df_merged[['start', 'Begin Time (s)', 'End Time (s)', 'Annotation', 'Selection', 'sex', 'test']], on='start', how='left')
        df['Annotation'] = np.where(df['Annotation'].isna(), 'None', df['Annotation'])

        list_of_dfs.append(df)

    all_annotated = pd.concat(list_of_dfs)

    # get sex and data split for None annnotation rows
    print(len(all_annotated))
    all_annotated_counts = all_annotated.value_counts(['file_name', 'sex', 'test']).reset_index()[['file_name', 'sex', 'test']]
    all_annotated = all_annotated.drop(columns=['sex', 'test'])
    all_annotated = all_annotated.merge(all_annotated_counts, how='left', on='file_name')
    print(len(all_annotated))

    if include_partials:
        all_annotated.to_feather(folder_name + '_partials' + '.ftr')
    else:
        all_annotated.to_feather(folder_name + '.ftr')

    return all_annotated
