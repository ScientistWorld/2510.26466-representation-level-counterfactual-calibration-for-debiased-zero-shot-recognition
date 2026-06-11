import os
import re
import glob

def extract_accuracy(file_path):
    """
    Extract overall accuracy from a log file.
    
    Args:
        file_path (str): Path to the log file.
        
    Returns:
        float or None: The extracted accuracy value or None if not found.
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    match = re.search(r'Overall accuracy:\s*([\d.]+)%', content)
    if match:
        return float(match.group(1))
    return None

def main(file_list):
    """
    Process a list of log files, extract accuracies, and sort by numbers in filenames.
    
    Args:
        file_list (list): List of file paths to process.
    """
    results = []
    for file_path in file_list:
        filename = os.path.basename(file_path)
        acc = extract_accuracy(file_path)
        if acc is not None:
            results.append((filename, acc))
    # Sort by numbers in filename from smallest to largest
    def extract_number(filename):
        match = re.search(r'(\d+\.\d+|\d+)', filename)
        return float(match.group(1)) if match else float('inf')
    results.sort(key=lambda x: extract_number(x[0]))
    for filename, acc in results:
        print(f"{extract_number(filename)}: {acc}%")
    
    clean_files()

def clean_files():
    """
    Prompt user to clean all generated txt files and delete them if confirmed.
    """
    print("Do you want to clean all generated txt files? (y/n)")
    choice = input()
    if choice == 'y':
        """Clean the generated files"""
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        # Delete all txt files in the param_logs directory
        log_files = glob.glob(os.path.join(script_dir, 'param_logs','*.txt'), recursive=True)
        for log_file in log_files:
            os.remove(log_file)
            print(f"Deleted: {log_file}")
        print("Cleaning completed!")

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    log_files = glob.glob(os.path.join(script_dir, 'param_logs', '*.txt'))
    main(log_files)
    