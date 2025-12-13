# main.py
import os
import numpy as np
from PIL import Image
from encoding import predicive_encoding_2d, predictive_decoding_2d
from image_loader import load_image_as_array
from Quantizer import Quantizer

def compression_menu():
    """Handle compression process - ALWAYS checks in same directory as main.py"""
    print("\n" + "="*60)
    print("COMPRESSION MENU")
    print("="*60)
    
    # Get image name WITH EXTENSION
    image_name = input("Enter image filename (e.g., 'image.jpg'): ").strip()
    
    # Get the directory where main.py is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    image_path = os.path.join(script_dir, image_name)
    
    # Check if file exists in the same directory as main.py
    if not os.path.exists(image_path):
        print(f"\nError: File '{image_name}' not found in program directory.")
        print(f"Program directory: {script_dir}")
        return None
    
    # File exists, continue
    print(f"\nFound image: {image_name}")
    
    # Get quantization bits
    k_input = input("Enter number of bits for quantization [default=2]: ").strip()
    if k_input:
        try:
            k_bits = int(k_input)
            if k_bits < 1 or k_bits > 8:
                print("Bits must be 1-8. Using default (2).")
                k_bits = 2
        except:
            print("Invalid input. Using default (2).")
            k_bits = 2
    else:
        k_bits = 2
    
    # Load and process image
    print(f"\nLoading image...")
    try:
        image_array = load_image_as_array(image_path)
        height, width, _ = image_array.shape
        print(f"Image size: {width}x{height} pixels")
        
        # Split channels
        R = image_array[:, :, 0].astype(np.int32)
        G = image_array[:, :, 1].astype(np.int32)
        B = image_array[:, :, 2].astype(np.int32)
        
        print(f"\nCompressing with k={k_bits} bits...")
        
        # Process each channel
        rgb_results = {}
        for name, channel in [('R', R), ('G', G), ('B', B)]:
            print(f"\nProcessing {name} channel...")
            results = predicive_encoding_2d(channel, k_bits)
            rgb_results[name] = results
            
            # Show quantization table for first channel only (as example)
            if name == 'R':
                print("\n" + "="*60)
                print("QUANTIZATION TABLE")
                print("="*60)
                results['quantizer'].display_quantization_table()
        
        # Save ONLY the 6 required RGB images
        print("\n" + "="*60)
        print("SAVING OUTPUT IMAGES")
        print("="*60)
        save_required_images(rgb_results, image_array)
        
        # Calculate compression ratio
        original_size = os.path.getsize(image_path)
        ratio, compressed_bits = calculate_compression_ratio(
            original_size, height, width, k_bits
        )
        
        print(f"\n{'='*60}")
        print("COMPRESSION RATIO CALCULATION")
        print(f"{'='*60}")
        print(f"Original image size: {original_size:,} bytes")
        print(f"Original bits: {height * width * 24:,}")
        print(f"Compressed bits: {compressed_bits:,}")
        print(f"Theoretical compression ratio: {ratio:.2f}:1")
        print(f"Bits saved: {height * width * 24 - compressed_bits:,}")
        print(f"Percentage saved: {(1 - compressed_bits/(height * width * 24)) * 100:.1f}%")
        print(f"{'='*60}")
        
        return {
            'rgb_results': rgb_results,
            'original_image': image_array,
            'k_bits': k_bits,
            'image_path': image_path,
            'height': height,
            'width': width
        }
        
    except Exception as e:
        print(f"Error during compression: {e}")
        return None

def save_required_images(rgb_results, original_image, output_dir="output_images"):
    """Save ONLY the 6 required RGB images as specified in requirements"""
    # Get script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Original Image
    original_rgb = original_image.astype(np.uint8)
    Image.fromarray(original_rgb).save(f"{output_dir}/Original.png")
    
    # 2. Predicted Image
    predicted_rgb = np.stack([rgb_results['R']['predicted'], 
                             rgb_results['G']['predicted'], 
                             rgb_results['B']['predicted']], axis=2).astype(np.uint8)
    Image.fromarray(predicted_rgb).save(f"{output_dir}/Predicted.png")
    
    # 3. Error Image (normalized)
    error_rgb = np.stack([rgb_results['R']['error'], 
                         rgb_results['G']['error'], 
                         rgb_results['B']['error']], axis=2)
    if error_rgb.max() > error_rgb.min():
        error_norm = ((error_rgb - error_rgb.min()) / 
                     (error_rgb.max() - error_rgb.min()) * 255).astype(np.uint8)
    else:
        error_norm = np.zeros_like(error_rgb, dtype=np.uint8)
    Image.fromarray(error_norm).save(f"{output_dir}/Error.png")
    
    # 4. Quantized Image (normalized)
    quantized_rgb = np.stack([rgb_results['R']['quantized'], 
                             rgb_results['G']['quantized'], 
                             rgb_results['B']['quantized']], axis=2)
    if quantized_rgb.max() > quantized_rgb.min():
        quant_norm = ((quantized_rgb - quantized_rgb.min()) / 
                     (quantized_rgb.max() - quantized_rgb.min()) * 255).astype(np.uint8)
    else:
        quant_norm = np.zeros_like(quantized_rgb, dtype=np.uint8)
    Image.fromarray(quant_norm).save(f"{output_dir}/Quantized.png")
    
    # 5. De-quantized Image (normalized)
    dequant_rgb = np.stack([rgb_results['R']['dequantized'], 
                           rgb_results['G']['dequantized'], 
                           rgb_results['B']['dequantized']], axis=2)
    if dequant_rgb.max() > dequant_rgb.min():
        dequant_norm = ((dequant_rgb - dequant_rgb.min()) / 
                       (dequant_rgb.max() - dequant_rgb.min()) * 255).astype(np.uint8)
    else:
        dequant_norm = np.zeros_like(dequant_rgb, dtype=np.uint8)
    Image.fromarray(dequant_norm).save(f"{output_dir}/De-quantized.png")
    
    # 6. Decompressed Image
    decompressed_rgb = np.stack([rgb_results['R']['decompressed'], 
                                rgb_results['G']['decompressed'], 
                                rgb_results['B']['decompressed']], axis=2).astype(np.uint8)
    Image.fromarray(decompressed_rgb).save(f"{output_dir}/Decompressed.png")
    
    print(f"\n6 required images saved to '{output_dir}' directory:")
    print(f"1. Original.png")
    print(f"2. Predicted.png")
    print(f"3. Error.png")
    print(f"4. Quantized.png")
    print(f"5. De-quantized.png")
    print(f"6. Decompressed.png")
    print(f"\n(Note: Error, Quantized, and De-quantized images are normalized for visualization)")

def calculate_compression_ratio(original_size, height, width, k_bits):
    """Calculate theoretical compression ratio"""
    total_pixels = height * width
    first_row_col = height + width - 1
    other_pixels = total_pixels - first_row_col
    
    original_bits = total_pixels * 24
    first_bits = first_row_col * 8 * 3
    other_bits = other_pixels * k_bits * 3
    header_bits = 3 * 3 * 32
    
    compressed_bits = first_bits + other_bits + header_bits
    ratio = original_bits / compressed_bits if compressed_bits > 0 else 0
    
    return ratio, compressed_bits

def decompression_menu(compression_data):
    """Handle decompression process"""
    if not compression_data:
        print("\nNo compression data available. Please compress an image first.")
        return
    
    print("\n" + "="*60)
    print("DECOMPRESSION MENU")
    print("="*60)
    
    rgb_results = compression_data['rgb_results']
    
    print("Reconstructing image...")
    reconstructed_channels = []
    
    for channel in ['R', 'G', 'B']:
        encoded = rgb_results[channel]['encoded']
        quantizer = rgb_results[channel]['quantizer']
        reconstructed = predictive_decoding_2d(encoded, quantizer)
        reconstructed_channels.append(reconstructed)
    
    reconstructed_image = np.stack(reconstructed_channels, axis=2)
    
    # Save decompressed image only (optional)
    save_option = input("\nSave decompressed image? (y/n): ").strip().lower()
    if save_option == 'y':
        filename = input("Enter filename [default='decompressed_output.jpg']: ").strip()
        if not filename:
            filename = "decompressed_output.jpg"
        
        # Save in script directory
        script_dir = os.path.dirname(os.path.abspath(__file__))
        filepath = os.path.join(script_dir, filename)
        Image.fromarray(reconstructed_image.astype(np.uint8)).save(filepath)
        print(f"Decompressed image saved as {filename}")
    
    # Calculate quality metrics
    try:
        mse = np.mean((compression_data['original_image'].astype(float) - 
                      reconstructed_image.astype(float)) ** 2)
        if mse > 0:
            psnr = 10 * np.log10(255**2 / mse)
            print(f"\nImage Quality Metrics:")
            print(f"  Mean Squared Error (MSE): {mse:.2f}")
            print(f"  Peak Signal-to-Noise Ratio (PSNR): {psnr:.2f} dB")
    except:
        pass

def main():
    """Main menu system"""
    compression_data = None
    
    while True:
        print("\n" + "="*60)
        print("PREDICTIVE IMAGE COMPRESSION SYSTEM")
        print("="*60)
        print("1. Compress Image")
        print("2. Decompress Image")
        print("3. Exit")
        print("="*60)
        
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == '1':
            compression_data = compression_menu()
            
        elif choice == '2':
            decompression_menu(compression_data)
            
        elif choice == '3':
            print("\nThank you for using the Predictive Image Compression System!")
            print("Goodbye!")
            break
            
        else:
            print("\nInvalid choice! Please enter 1, 2, or 3.")

if __name__ == "__main__":
    print("Welcome to Predictive Image Compression System!")
    print(f"Program directory: {os.path.dirname(os.path.abspath(__file__))}")
    main()