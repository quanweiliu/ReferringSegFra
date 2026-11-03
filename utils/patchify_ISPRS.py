import os
import argparse
import rasterio
import cv2


def _patch_starts(length, patch_size, stride):
    """生成单个方向的不重复起点，最后一个窗口恰好覆盖边缘。"""
    if length <= patch_size:
        return [0]

    last_start = length - patch_size
    starts = list(range(0, last_start + 1, stride))
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def make_patches(im_dir, out_dir, patch_size=512, stride=200, out_format='tif', prefix='train_'):
    """完整覆盖每张原图，每个窗口仅保存一次；窗口之间允许重叠。

    小于 patch_size 的方向在右侧或底部复制边缘补齐，不改变原有像素。
    同一 prefix 的旧切片不能混入新结果，请使用新的输出目录。
    """
    if patch_size <= 0 or not 0 < stride <= patch_size:
        raise ValueError('patch_size must be positive and 0 < stride <= patch_size is required for full coverage.')
    if not os.path.isdir(im_dir):
        raise NotADirectoryError(im_dir)
    if out_format not in {'tif', 'png', 'jpg'}:
        raise ValueError('out_format must be tif, png, or jpg.')

    output_path = os.path.realpath(out_dir)
    if os.path.realpath(im_dir) == output_path:
        raise ValueError('Input and output directories must be different.')

    extensions = {'.tif', '.tiff', '.png', '.jpg', '.jpeg'}
    # 在写入前固定输入清单；即使输出目录在输入目录内，也不重复读取输出。
    image_paths = []
    for path, subdirs, files in os.walk(im_dir):
        subdirs[:] = sorted(
            name for name in subdirs
            if os.path.realpath(os.path.join(path, name)) != output_path
        )
        image_paths.extend(
            os.path.join(path, name) for name in sorted(files)
            if os.path.splitext(name)[1].lower() in extensions
        )
    if not image_paths:
        raise ValueError(f'No supported images found in {im_dir}.')

    os.makedirs(out_dir, exist_ok=True)
    for name in os.listdir(out_dir):
        if name.startswith(prefix) and os.path.splitext(name)[1].lower() in extensions:
            raise FileExistsError(
                f'Existing patches for prefix {prefix!r} found in {out_dir}. '
                'Use a new output directory to avoid mixing old and new patches.'
            )

    # 编号贯穿全部原图和子目录，避免在子目录中重新从 0 开始覆盖文件。
    index = 0
    for image_path in image_paths:
        with rasterio.open(image_path) as src:
            image = src.read().transpose(1, 2, 0)
        height, width = image.shape[:2]
        x_starts = _patch_starts(width, patch_size, stride)
        y_starts = _patch_starts(height, patch_size, stride)

        pad_right = max(0, patch_size - width)
        pad_bottom = max(0, patch_size - height)
        if pad_right or pad_bottom:
            image = cv2.copyMakeBorder(
                image, 0, pad_bottom, 0, pad_right, cv2.BORDER_REPLICATE
            )

        for y in y_starts:
            for x in x_starts:
                tile = image[y:y + patch_size, x:x + patch_size]
                im_name = f'{prefix}{index}.{out_format}'
                save_path = os.path.join(out_dir, im_name)
                if not cv2.imwrite(save_path, tile):
                    raise IOError(f'Failed to write patch: {save_path}')
                index += 1

        print(f'{image_path}: {width}x{height} -> {len(x_starts) * len(y_starts)} patches')

    print(f'Saved {index} patches to {out_dir}.')
    return index


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--in_dir', type=str, default=None, help='directory containing images to be patchified', required=True)
    parser.add_argument('--out_dir', type=str, default=None, help='output directory without existing patches for this prefix', required=True)
    parser.add_argument('--patch_size', type=int, default=512, help='size of the square patches to be created in pixels per side') # 256
    parser.add_argument('--stride', type=int, default=400, help='number of pixels to move the window creating the patches') # 400
    parser.add_argument('--output_format', choices=['png', 'tif', 'jpg'], default='tif')
    parser.add_argument('--prefix', choices=['train_', 'val_', 'test_'], required=True)
    opt = parser.parse_args()

    make_patches(opt.in_dir, opt.out_dir, opt.patch_size, opt.stride, out_format=opt.output_format, prefix=opt.prefix)



# ls -l | grep "^-" | wc -l
# ls -lR | grep "^-" | wc -l

# python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/Val_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/VaihingenRef/DSM --patch_size 480 --stride 240 --prefix val_
# python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/val_imagesCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/VaihingenRef/images --patch_size 480 --stride 240 --prefix val_
# python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/val_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/VaihingenRef/masks --patch_size 480 --stride 240 --prefix val_


# python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/test_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/VaihingenRef/DSM --patch_size 480 --stride 240 --prefix test_
# python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/test_imagesCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/VaihingenRef/images --patch_size 480 --stride 240 --prefix test_
# python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/test_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/VaihingenRef/masks --patch_size 480 --stride 240 --prefix test_


# python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/Train_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/VaihingenRef/DSM --patch_size 480 --stride 240 --prefix train_
# python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/train_imagesCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/VaihingenRef/images --patch_size 480 --stride 240 --prefix train_
# python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/train_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/VaihingenRef/masks --patch_size 480 --stride 240 --prefix train_


# test
# python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/test_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen/DSM256 --patch_size 256 --stride 200
# python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/test_imagesCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen/images256 --patch_size 256 --stride 200
# python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/test_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen/masks256 --patch_size 256 --stride 200


# train
# python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/Train_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen/DSM256 --patch_size 256 --stride 200
# python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/train_imagesCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen/images256 --patch_size 256 --stride 200
# python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/train_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen/masks256 --patch_size 256 --stride 200


# val
# python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/Val_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen/DSM256 --patch_size 256 --stride 200
# python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/val_imagesCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen/images256 --patch_size 256 --stride 200
# python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/val_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen/masks256 --patch_size 256 --stride 200






#############################################################################################################################################################################






# python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/test_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/PotsdamRef/DSM --patch_size 864 --stride 432 --prefix test_
# python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/test_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/PotsdamRef/masks --patch_size 864 --stride 432 --prefix test_
# python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/test_IRRG --out_dir /home/icclab/Documents/lqw/DatasetMMF/PotsdamRef/images --patch_size 864 --stride 432 --prefix test_

# python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/train_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/PotsdamRef/DSM --patch_size 864 --stride 432 --prefix train_
# python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/train_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/PotsdamRef/masks --patch_size 864 --stride 432 --prefix train_
# python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/train_IRRG --out_dir /home/icclab/Documents/lqw/DatasetMMF/PotsdamRef/images --patch_size 864 --stride 432 --prefix train_

# python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/val_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/PotsdamRef/DSM --patch_size 864 --stride 432 --prefix val_
# python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/val_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/PotsdamRef/masks --patch_size 864 --stride 432 --prefix val_
# python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/val_IRRG --out_dir /home/icclab/Documents/lqw/DatasetMMF/PotsdamRef/images --patch_size 864 --stride 432 --prefix val_




# test
# python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/test_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam/DSM256 --patch_size 512 --stride 400
# python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/test_RGBCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam/images256 --patch_size 512 --stride 400
# python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/test_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam/masks256 --patch_size 512 --stride 400


# train
# python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/train_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam/DSM256 --patch_size 512 --stride 400
# python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/train_RGBCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam/images256 --patch_size 512 --stride 400
# python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/train_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam/masks256 --patch_size 512 --stride 400


# val
# python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/val_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam/DSM256 --patch_size 512 --stride 400
# python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/val_RGBCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam/images256 --patch_size 512 --stride 400
# python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/val_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam/masks256 --patch_size 512 --stride 400




# ls -l | grep "^-" | wc -l





# # bug version.
# import os
# import argparse
# import rasterio
# import cv2

# def make_patches(im_dir, out_dir, patch_size=512, stride=200, out_format='tif', prefix='train_'):

#     if not os.path.exists(out_dir):
#         os.makedirs(out_dir)
        
#     # image_dataset = []  
#     for path, subdirs, files in os.walk(im_dir):
#         subdirs.sort()
#         dirname = path.split(os.path.sep)[-1]
#         images = sorted(os.listdir(path))  #List of all image names in this subdirectory
        
#         index = 0
#         for image_name in images:
#             if image_name.endswith(".jpg") or \
# 				image_name.endswith(".png") or \
# 				image_name.endswith(".tif"):   # Only read jpg images...

#                 with rasterio.open(os.path.join(path, image_name)) as src:
#                     # image = cv2.imread(os.path.join(path, image_name), 1)  # Read each image as BGR
#                     image = src.read().transpose(1, 2, 0)
#                     profile = src.profile
#                     # print(os.path.join(path, image_name))
#                     # print(image)
#                     print(image.shape)
                
#                 '''
#                 如果 x + patch_size > image.shape[1]，则 x = image.shape[1] - patch_size
#                 x = image.shape[1] - patch_size 这句话的意思是，在最后一个patch的时候通过向后重叠的方式来生成patch，以保证不会有遗漏
#                 '''
                # for x in range(0, image.shape[0], stride):
                #     for y in range(0, image.shape[1], stride):
                        
                #         # im_name = image_name[:-4] + '_' + str(x) + '_' + str(y) + '.'+ out_format
                #         # print(im_name)

                #         if (y + patch_size > image.shape[0]): # check if x is out of bound
                #             y = image.shape[0] - patch_size
                #         if (x + patch_size > image.shape[1]): # check if y is out of bounds
                #             x = image.shape[1] - patch_size
                #         tile = image[y : y+patch_size, x : x+patch_size]

                #         im_name = prefix + str(index) + '.'+ out_format
                #         index = index + 1
                #         print(im_name)

                #         # with rasterio.open(os.path.join(out_dir, im_name), 'w', **profile) as dst:
                #         #     dst.write(tile)
                #         cv2.imwrite(os.path.join(out_dir, im_name), tile)
                # # print("tile", tile.shape)
                # # break

# if __name__ == '__main__':
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--in_dir', type=str, default=None, help='directory containing images to be patchified', required=True)
#     parser.add_argument('--out_dir', type=str, default=None, help='directory to save the patches to', required=True)
#     parser.add_argument('--patch_size', type=int, default=512, help='size of the square patches to be created in pixels per side') # 256
#     parser.add_argument('--stride', type=int, default=400, help='number of pixels to move the window creating the patches') # 400
#     parser.add_argument('--output_format', choices=['png', 'tif', 'jpg'], default='tif')
#     parser.add_argument('--prefix', choices=['train_', 'val_', 'test_'], required=True, default='tif')
#     opt = parser.parse_args()

#     make_patches(opt.in_dir, opt.out_dir, opt.patch_size, opt.stride, out_format=opt.output_format, prefix=opt.prefix)



# # ls -l | grep "^-" | wc -l
# # ls -lR | grep "^-" | wc -l

# # python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/Val_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/VaihingenRef/DSM --patch_size 480 --stride 240 --prefix val_
# # python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/val_imagesCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/VaihingenRef/images --patch_size 480 --stride 240 --prefix val_
# # python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/val_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/VaihingenRef/masks --patch_size 480 --stride 240 --prefix val_


# # python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/test_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/VaihingenRef/DSM --patch_size 480 --stride 240 --prefix test_
# # python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/test_imagesCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/VaihingenRef/images --patch_size 480 --stride 240 --prefix test_
# # python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/test_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/VaihingenRef/masks --patch_size 480 --stride 240 --prefix test_


# # python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/Train_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/VaihingenRef/DSM --patch_size 480 --stride 240 --prefix train_
# # python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/train_imagesCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/VaihingenRef/images --patch_size 480 --stride 240 --prefix train_
# # python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/train_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/VaihingenRef/masks --patch_size 480 --stride 240 --prefix train_


# # test
# # python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/test_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen/DSM256 --patch_size 256 --stride 200
# # python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/test_imagesCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen/images256 --patch_size 256 --stride 200
# # python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/test_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen/masks256 --patch_size 256 --stride 200


# # train
# # python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/Train_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen/DSM256 --patch_size 256 --stride 200
# # python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/train_imagesCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen/images256 --patch_size 256 --stride 200
# # python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/train_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen/masks256 --patch_size 256 --stride 200


# # val
# # python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/Val_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen/DSM256 --patch_size 256 --stride 200
# # python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/val_imagesCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen/images256 --patch_size 256 --stride 200
# # python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen_Orgin/val_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Vaihingen/masks256 --patch_size 256 --stride 200






# #############################################################################################################################################################################






# # python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/test_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/PotsdamRef/DSM --patch_size 864 --stride 432 --prefix test_
# # python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/test_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/PotsdamRef/masks --patch_size 864 --stride 432 --prefix test_
# # python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/test_IRRG --out_dir /home/icclab/Documents/lqw/DatasetMMF/PotsdamRef/images --patch_size 864 --stride 432 --prefix test_

# # python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/train_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/PotsdamRef/DSM --patch_size 864 --stride 432 --prefix train_
# # python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/train_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/PotsdamRef/masks --patch_size 864 --stride 432 --prefix train_
# # python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/train_IRRG --out_dir /home/icclab/Documents/lqw/DatasetMMF/PotsdamRef/images --patch_size 864 --stride 432 --prefix train_

# # python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/val_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/PotsdamRef/DSM --patch_size 864 --stride 432 --prefix val_
# # python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/val_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/PotsdamRef/masks --patch_size 864 --stride 432 --prefix val_
# # python patchify_ISPRS.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/val_IRRG --out_dir /home/icclab/Documents/lqw/DatasetMMF/PotsdamRef/images --patch_size 864 --stride 432 --prefix val_




# # test
# # python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/test_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam/DSM256 --patch_size 512 --stride 400
# # python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/test_RGBCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam/images256 --patch_size 512 --stride 400
# # python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/test_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam/masks256 --patch_size 512 --stride 400


# # train
# # python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/train_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam/DSM256 --patch_size 512 --stride 400
# # python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/train_RGBCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam/images256 --patch_size 512 --stride 400
# # python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/train_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam/masks256 --patch_size 512 --stride 400


# # val
# # python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/val_DSMCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam/DSM256 --patch_size 512 --stride 400
# # python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/val_RGBCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam/images256 --patch_size 512 --stride 400
# # python patchify.py --in_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam_Orgin/val_masksCopy --out_dir /home/icclab/Documents/lqw/DatasetMMF/Potsdam/masks256 --patch_size 512 --stride 400




# # ls -l | grep "^-" | wc -l