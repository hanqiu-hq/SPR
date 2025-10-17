from PIL import Image, ImageOps


def crop_local_region(image: Image, region):
    """
    Crop a square area within the image based on the given region, following the given procedure.

    Args:
        image (PIL.Image): The original image.
        region (list): The [x0, y0, x1, y1] coordinates of the region to be processed.

    Returns:
        PIL.Image: The cropped square image with the required properties.
    """
    width, height = image.size
    x0, y0, x1, y1 = region

    # Calculate the width and height of the region
    region_width = x1 - x0
    region_height = y1 - y0

    # Calculate the ratio of the longest side to the shortest side
    longest_side = max(region_width, region_height)
    shortest_side = min(region_width, region_height)
    ratio = longest_side / shortest_side

    if ratio >= 2:
        # Ratio >= 2: Take the longer side as the length of the cropped square
        # Expand the short side by 1.5 times, then apply zero-padding to make a square
        if region_width > region_height:
            new_height = min(height, int(region_height * 1.5))
            crop_x0 = max(0, x0)
            crop_y0 = max(0, (y0 + y1) // 2 - new_height // 2)
            crop_x1 = min(width, x1)
            crop_y1 = min(height, crop_y0 + new_height)
        else:
            new_width = min(width, int(region_width * 1.5))
            crop_x0 = max(0, (x0 + x1) // 2 - new_width // 2)
            crop_y0 = max(0, y0)
            crop_x1 = min(width, crop_x0 + new_width)
            crop_y1 = min(height, y1)
    else:
        # Ratio < 2: Expand both sides by 1.5 times, then apply zero-padding to make a square
        new_width = int(region_width * 1.5)
        new_height = int(region_height * 1.5)
        crop_x0 = max(0, (x0 + x1) // 2 - new_width // 2)
        crop_y0 = max(0, (y0 + y1) // 2 - new_height // 2)
        crop_x1 = min(width, crop_x0 + new_width)
        crop_y1 = min(height, crop_y0 + new_height)

    # Crop the image and apply zero-padding if needed to make a square
    cropped_image = image.crop((crop_x0, crop_y0, crop_x1, crop_y1))
    cropped_width, cropped_height = cropped_image.size

    # Calculate padding to make the cropped image a square
    padding_left = padding_right = padding_top = padding_bottom = 0
    if cropped_width > cropped_height:
        padding_top = padding_bottom = (cropped_width - cropped_height) // 2
    elif cropped_height > cropped_width:
        padding_left = padding_right = (cropped_height - cropped_width) // 2

    # Apply padding to make it a square
    padded_image = ImageOps.expand(cropped_image, border=(padding_left, padding_top, padding_right, padding_bottom), fill=0)

    return padded_image, None


def crop_square_image(image: Image, region):
    """
    Crop the image into a square using the shortest edge of the image,
    ensuring the given region is contained within the square. Also output
    the new coordinates of the given region in the cropped image.

    Args:
        image (PIL.Image): The original image.
        region (list): The [x0, y0, x1, y1] coordinates of the region to be included.

    Returns:
        (PIL.Image, list): The cropped square image and the new coordinates
                           of the region in the cropped image.
    """
    width, height = image.size
    x0, y0, x1, y1 = region

    # Find the shortest edge of the image
    square_size = min(width, height)

    # Ensure the region fits within the square
    region_width = x1 - x0
    region_height = y1 - y0

    # The square size should be at least as large as the largest dimension of the region
    square_size = max(square_size, region_width, region_height)

    # Calculate the top-left corner of the square crop such that it contains the region
    crop_x0 = max(0, min(width - square_size, x1 - square_size))
    crop_y0 = max(0, min(height - square_size, y1 - square_size))

    crop_x1 = crop_x0 + square_size
    crop_y1 = crop_y0 + square_size

    # Ensure the cropped region stays within image bounds
    crop_x1 = min(crop_x1, width)
    crop_y1 = min(crop_y1, height)

    # Crop the square region
    cropped_image = image.crop((crop_x0, crop_y0, crop_x1, crop_y1))

    # Calculate new coordinates of the given region in the cropped image
    new_x0 = x0 - crop_x0
    new_y0 = y0 - crop_y0
    new_x1 = x1 - crop_x0
    new_y1 = y1 - crop_y0

    new_region = [new_x0, new_y0, new_x1, new_y1]

    return cropped_image, new_region