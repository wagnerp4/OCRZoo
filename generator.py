import os
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageEnhance
import random
import time
import csv
import string
import argparse
from tqdm import tqdm
import numpy as np
import albumentations as A
from fontTools.ttLib import TTFont
import glob
import logging
import shutil
logging.getLogger("fontTools.ttLib.tables._p_o_s_t").setLevel(logging.ERROR)

def generate(input_path, output_dir, bytes_to_read, chunk_count=50,
            min_chunk_length=1, max_chunk_length=100, create_csv=False,
            wordbased=False):
    """
    Generates text images using PIL with similar logic to trdg_generator
    """
    start_time = time.time()
    with open(input_path, 'r', encoding='utf-8') as file:
        text = file.read(bytes_to_read)

    text_chunks = split_text(text, wordbased=wordbased,
                           min_length=min_chunk_length, max_length=max_chunk_length)
    
    # Creates and deletes existing output directory
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)

    image_dir_path = os.path.join(output_dir, 'images')
    os.makedirs(image_dir_path, exist_ok=True)

    # Setup label files
    labels_txt_path = os.path.join(output_dir, 'labels.txt')
    if create_csv:
        csv_file = open(os.path.join(output_dir, 'labels.csv'), 'w', newline='', encoding='utf-8')
        writer = csv.writer(csv_file)
        writer.writerow(['img_path', 'text'])
    else:
        csv_file = None
        writer = None

    background_dir = 'data/generation/assets/backgrounds'

    # Get supported fonts
    font_dir = 'data/generation/assets/fonts/combined'
    all_chars = string.printable[:-6] + "ăâîșțĂÂÎȘȚ" + " "
    supported_fonts = get_random_font(font_dir, all_chars)
    if not supported_fonts:
        print("No fonts support the required Romanian characters.")
        return

    k = 0  # file index
    images = []  # collect chunk-level images
    page_string = ''  # string containing all chunk strings in one page

    with open(labels_txt_path, "a", encoding='utf-8') as f:
        for i, chunk in enumerate(tqdm(text_chunks, desc="Generating chunks..")):

            # Modify image width calculation to be more proportional to text length
            base_width = 512  # minimum width
            chars_per_pixel = 10  # approximate number of characters that fit in base_width
            estimated_width = max(base_width, int(len(chunk) * (base_width / chars_per_pixel)))
            image_width = min(1024, estimated_width)  # cap at 1024px
            image_height = 64
            
            # Create image
            img = Image.new('RGB', (image_width, image_height), color='white')
            if background_dir:
                img = Image.new('RGBA', (image_width, image_height), color=(255, 255, 255, 0))
                
            draw = ImageDraw.Draw(img)

            # Calculate font size
            font_path = random.choice(supported_fonts)
            font_size = calculate_font_size(draw, chunk, font_path, image_width, image_height)
            font = ImageFont.truetype(font_path, font_size)

            # Center text
            text_bbox = draw.textbbox((0,0), chunk, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]

            x = (image_width - text_width) // 2
            y = (image_height - text_height) // 2

            if background_dir:
                # Draw text with slight transparency for better blending
                draw.text((x, y), chunk, font=font, fill=(0, 0, 0, 230))

                # Get and prepare background
                bg_img = get_random_background(background_dir)
                if bg_img:
                    # Resize background to fit our image
                    bg_img = bg_img.resize((image_width, image_height), Image.Resampling.LANCZOS)
                    
                    # Create a new image with the background
                    combined = Image.new('RGB', (image_width, image_height), (255, 255, 255))
                    combined.paste(bg_img, (0, 0))
                    
                    # Paste the text image onto the background
                    combined.paste(img, (0, 0), img)
                    
                    # Convert back to RGB for further processing
                    img = combined
            else:
                # Draw text
                draw.text((x, y), chunk, font=font, fill='black')

            # Apply enhancements and augmentations
            img = ImageEnhance.Sharpness(img).enhance(random.uniform(1.2, 1.8))
            img = ImageEnhance.Contrast(img).enhance(random.uniform(1.2, 1.8))

            # Apply albumentations
            img_array = np.array(img)
            augmented = define_augmentations()(image=img_array)
            augmented_img = Image.fromarray(augmented['image'].astype(np.uint8))

            images.append(augmented_img)
            page_string += chunk + ' '

            # Combine images when chunk count is reached
            if ((i + 1) % chunk_count == 0 or i == len(text_chunks) - 1):
                if images:
                    max_width = max(img.width for img in images)
                    line_height = max(img.height for img in images)
                    total_height = len(images) * line_height
                    combined_image = Image.new('RGB', (max_width, total_height), (255, 255, 255))
                    current_height = 0

                    for img in images:
                        combined_image.paste(img, (0, current_height))
                        current_height += line_height

                    img_filename = os.path.join(image_dir_path, f'image{k}.png')
                    combined_image.save(img_filename)

                    f.write(f'{img_filename}\t{page_string}\n')
                    if create_csv:
                        writer.writerow([img_filename, page_string.strip()])

                    k += 1
                    images = []
                    page_string = ''

    if csv_file:
        csv_file.close()

    print(
        'Generation time:', int(time.time() - start_time), 'seconds',
        '\nImage count:', k
    )

def split_text(text, wordbased=False, min_length=1, max_length=100):
    """
    Splits text into sentences.
    """
    words = text.split()
    if wordbased:
        return words

    chunks = []
    i = 0
    current_chunk = []
    current_length = 0

    while i < len(words):
        rand = random.random()
        if rand < 0.4:
            chunk_size = 1
        elif rand < 0.7:
            chunk_size = 2
        elif rand < 1.0:
            chunk_size = random.choice([3, 4])
        
        if rand < 1.0:  # Handle fixed-size chunks
            chunk = ' '.join(words[i:i+chunk_size])
            if len(chunk) <= max_length:
                chunks.append(chunk)
            i += chunk_size
        else:  # Handle variable-length chunks
            target_length = random.randint(min_length, max_length)
            while i < len(words) and current_length + len(words[i]) + 1 <= target_length:
                current_chunk.append(words[i])
                current_length += len(words[i]) + 1
                i += 1
            
            if current_chunk:
                chunk = ' '.join(current_chunk)
                if min_length <= len(chunk) <= max_length:
                    chunks.append(chunk)
                current_chunk, current_length = [], 0

    # Handle any remaining chunk
    if current_chunk:
        chunk = ' '.join(current_chunk)
        if min_length <= len(chunk) <= max_length:
            chunks.append(chunk)

    return chunks

def can_render_chars(font_path, characters):
    """
    Check if the font can render the specified characters.
    
    Args:
        font_path (str): The path to the font file.
        characters (str): The characters to check for support.
        
    Returns:
        bool: True if the font can render all specified characters, False otherwise.
        list: A list of characters that the font is missing.
    """
    font = TTFont(font_path)
    if 'cmap' not in font:
        return False, characters
    cmap = font['cmap'].getBestCmap()
    if cmap is None:
        # This font's cmap is not compatible or empty; skip it.
        return False, characters

    missing_chars = [char for char in characters if ord(char) not in cmap]
    return (len(missing_chars) == 0), missing_chars

def get_random_background(background_dir):
    """
    Get a random background image from the specified directory.
    
    Args:
        background_dir (str): Directory containing background images
    Returns:
        PIL.Image: Background image
    """
    backgrounds = glob.glob(os.path.join(background_dir, '*.[jp][pn][g]'))  # Get .jpg, .png, .jpeg
    if not backgrounds:
        return None
    bg_path = random.choice(backgrounds)
    return Image.open(bg_path).convert('RGB')

def get_random_font(font_dir, test_characters):
    """
    Get a random font that supports the specified characters.
    
    Args:
        font_dir (str): The directory containing font files.
        test_characters (str): The characters to test for support.
        
    Returns:
        list: A list of paths to font files that support the specified characters.
    """
    supported_fonts = []
    fonts = [os.path.join(font_dir, font) for font in os.listdir(font_dir) if font.endswith('.ttf')]
    for font_path in fonts:
        try:
            can_render, missing_chars = can_render_chars(font_path, test_characters)
            if can_render:
                supported_fonts.append(font_path)
            else:
                 #print(f"Font {font_path} is missing characters: {''.join(missing_chars)}")
                 pass
        except Exception as e:
            #print(f"Error with font {font_path}: {e}")
            pass

    print(f'{len(supported_fonts)}/{len(fonts)} supported fonts.')
    
    return supported_fonts

def calculate_font_size(draw, sentence, font_path, image_width, image_height, max_font_size=64):
    """
    Calculate optimal font size with better proportions
    """
    font_size = max_font_size
    min_font_size = 24  # Set minimum font size to prevent too small text

    while font_size >= min_font_size:
        font = ImageFont.truetype(font_path, font_size)
        text_bbox = draw.textbbox((0,0), sentence, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]

        # Check if text fits within 90% of the image dimensions
        if text_width <= image_width * 0.9 and text_height <= image_height * 0.8:
            break

        font_size -= 1

    return max(font_size, min_font_size)

def define_augmentations():
    """
    These augmentations happen on top of the image creation.
    """
    return A.Compose([

        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.4),
            A.MotionBlur(p=0.2),
            #A.MedianBlur(blur_limit=3, p=0.1),
            #A.Blur(blur_limit=3, p=0.1),
            A.GaussianBlur(blur_limit=3, p=0.1),
        ], p=0.15), # Add these back in to help blend with backgrounds

        # #A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.2, rotate_limit=20, p=0.3),
        # A.OneOf([
        #     A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
        #     A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.4),
        #     A.RGBShift(r_shift_limit=20, g_shift_limit=20, b_shift_limit=20, p=0.4),
        # ], p=0.5),

        # A.OneOf([
        #     A.RandomShadow(p=0.2),
        #     A.RandomRain(p=0.1),
        #     A.RandomSnow(p=0.1),
        #     A.RandomFog(p=0.1),
        # ], p=0.3),

        # A.OneOf([
        #     A.CLAHE(p=0.2),
        #     A.ToGray(p=0.2),
        #     A.ChannelShuffle(p=0.2),
        # ], p=0.3),

        A.Perspective(scale=(0.05, 0.1), keep_size=True, p=0.3),
        # A.PiecewiseAffine(scale=(0.02, 0.05), p=0.3),
        # A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
        A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.2),
        # ToTensorV2()
    ])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate text images using PIL.")
    parser.add_argument("input_path", type=str, help="Path to the input text file.")
    parser.add_argument("output_dir", type=str, help="Directory to save the output images and labels.")
    parser.add_argument("--bytes_to_read", type=int, default=10**6, help="Number of bytes to read from the input file.")
    parser.add_argument("--chunk_count", type=int, default=50, help="Number of text-rows per page.")
    parser.add_argument("--chunk_length", type=int, default=100, help="Maximum length of text row.")
    parser.add_argument("--create_csv", type=bool, default=True, help="Whether to create a CSV file with labels.")
    parser.add_argument("--wordbased", type=bool, default=False, help="Word-per-image mode")

    args = parser.parse_args()

    generate(
        input_path=args.input_path,
        output_dir=args.output_dir,
        bytes_to_read=args.bytes_to_read,
        chunk_count=args.chunk_count,
        min_chunk_length=1,
        max_chunk_length=args.chunk_length,
        create_csv=args.create_csv,
        wordbased=args.wordbased
    )
