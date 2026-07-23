from pathlib import Path
import pandas as pd

def get_data_csv(dataset_name):
    train_path_ims = f'data/{dataset_name}/train/images'
    train_path_gts = f'data/{dataset_name}/train/labels'
    train_path_masks = f'data/{dataset_name}/train/masks'
    test_path_ims = f'data/{dataset_name}/test/images'
    test_path_gts = f'data/{dataset_name}/test/labels'
    test_path_masks = f'data/{dataset_name}/test/masks'

    train_im_names = sorted(str(path) for path in Path(train_path_ims).iterdir() if path.is_file())
    train_gt_names = sorted(str(path) for path in Path(train_path_gts).iterdir() if path.is_file())
    train_mask_names = sorted(str(path) for path in Path(train_path_masks).iterdir() if path.is_file()) if Path(train_path_masks).exists() else None

    test_im_names = sorted(str(path) for path in Path(test_path_ims).iterdir() if path.is_file())
    test_gt_names = sorted(str(path) for path in Path(test_path_gts).iterdir() if path.is_file())
    test_mask_names = sorted(str(path) for path in Path(test_path_masks).iterdir() if path.is_file()) if Path(test_path_masks).exists() else None

    all_dict = {
        'im_paths': train_im_names + test_im_names,
        'gt_paths': train_gt_names + test_gt_names,
    }
    if train_mask_names is not None and test_mask_names is not None:
        all_dict['mask_paths'] = train_mask_names + test_mask_names
    df_drive_all = pd.DataFrame(all_dict)

    train_dict = {
        'im_paths': train_im_names,
        'gt_paths': train_gt_names,
    }
    if train_mask_names is not None:
        train_dict['mask_paths'] = train_mask_names
    df_drive_train = pd.DataFrame(train_dict)

    test_dict = {
        'im_paths': test_im_names,
        'gt_paths': test_gt_names,
    }
    if test_mask_names is not None:
        test_dict['mask_paths'] = test_mask_names
    df_drive_test = pd.DataFrame(test_dict)

    n_train = int(len(train_im_names) * 0.8)
    df_drive_train, df_drive_val = df_drive_train[:n_train], df_drive_train[n_train:]

    df_drive_train.to_csv(f'data/{dataset_name}/train.csv', index=False)
    df_drive_val.to_csv(f'data/{dataset_name}/val.csv', index=False)
    df_drive_test.to_csv(f'data/{dataset_name}/test.csv', index=False)
    df_drive_all.to_csv(f'data/{dataset_name}/test_all.csv', index=False)


if __name__ == "__main__":
    get_data_csv("chase_aug")
    get_data_csv("drive_aug")
    get_data_csv("stare_aug")
    