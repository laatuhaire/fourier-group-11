import cv2
import numpy as np
import matplotlib.pyplot as plt

def get_enhanced_fingerprint(path):
    # Load image in grayscale
    img = cv2.imread(path, 0)
    if img is None: 
        return None
    
    # Fourier Transform to move to frequency domain
    dft_shift = np.fft.fftshift(np.fft.fft2(img))
    rows, cols = img.shape
    crow, ccol = rows // 2, cols // 2
    
    # Create Bandpass Mask
    mask = np.zeros((rows, cols), np.uint8)
    cv2.circle(mask, (ccol, crow), 75, 1, -1) # High-pass
    cv2.circle(mask, (ccol, crow), 15, 0, -1) # Low-pass
    
    # Apply mask and transform back to spatial domain
    f_filtered = dft_shift * mask
    img_back = np.abs(np.fft.ifft2(np.fft.ifftshift(f_filtered)))
    
    # Normalize and Binarize (Otsu's Forensic method)
    img_norm = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, binary = cv2.threshold(img_norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary

# --- THE CONTINUOUS SYSTEM LOOP ---
print("--- BIOMETRIC RECOGNITION SYSTEM READY ---")
print("Type 'exit' at any prompt to stop the program.\n")

while True:
    db_id = input("Select Image from Database (1-10): ").strip().lower()
    if db_id in ['exit', 'q']: break
        
    input_id = input("Place Finger on Scanner (1-10): ").strip().lower()
    if input_id in ['exit', 'q']: break

    # Attempt to process images
    img_db = get_enhanced_fingerprint(f"{db_id}.jpg")
    img_input = get_enhanced_fingerprint(f"{input_id}.jpg")

    if img_db is not None and img_input is not None:
        # Match dimensions
        img_input = cv2.resize(img_input, (img_db.shape[1], img_db.shape[0]))
        
        # Calculate Similarity Score
        match_score = np.sum(img_db == img_input) / img_db.size
        
        # Determine Results
        is_match = match_score > 0.85
        result_text = "ACCESS GRANTED" if is_match else "ACCESS DENIED"
        color = 'green' if is_match else 'red'
        
        print(f"Result: {result_text} ({match_score*100:.2f}% match)")

        # Display Comparison
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1); plt.imshow(img_db, cmap='gray'); plt.title(f"DB User {db_id}")
        plt.subplot(1, 2, 2); plt.imshow(img_input, cmap='gray'); plt.title(f"Scan User {input_id}")
        plt.suptitle(f"Score: {match_score*100:.2f}% | {result_text}", fontsize=14, color=color, fontweight='bold')
        
        # plt.show() blocks the loop until you close the window. 
        # Close the image window to proceed to the next input.
        plt.show() 
    else:
        print("\n[ERROR] Files not found. Please ensure images are named 1.jpg, 2.jpg, etc.")
        print("-" * 30)

print("System Shutting Down...")