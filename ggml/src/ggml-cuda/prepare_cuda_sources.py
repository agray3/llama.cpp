#!/usr/bin/env python3
"""
Script to prepare CUDA sources for build by inserting cudaGridDependencySynchronize(); 
at the start of every CUDA kernel in all .cu and .cuh files.

This script:
1. Copies original CUDA files to a build directory
2. Identifies CUDA kernel functions (marked with __global__)
3. Inserts cudaGridDependencySynchronize(); as the first statement in each kernel
4. Preserves original files unchanged
5. Can be integrated into CMake build process
"""

import os
import re
import glob
import argparse
import shutil
from pathlib import Path

def find_cuda_files(directory):
    """Find all .cu and .cuh files in the directory and subdirectories."""
    cuda_files = []
    for pattern in ['**/*.cu', '**/*.cuh']:
        cuda_files.extend(glob.glob(os.path.join(directory, pattern), recursive=True))
    return sorted(cuda_files)

def is_in_comment(content, pos):
    """Check if a position is inside a comment block."""
    # Look backwards from position to find if we're in a comment
    lines_before = content[:pos].split('\n')
    current_line = lines_before[-1] if lines_before else ""
    
    # Check if current line starts with // (single line comment)
    if current_line.strip().startswith('//'):
        return True
    
    # Check for multi-line comments /* ... */
    # Count open and close comment markers before this position
    text_before = content[:pos]
    open_comments = text_before.count('/*')
    close_comments = text_before.count('*/')
    
    # If we have more opens than closes, we're inside a comment
    return open_comments > close_comments

def process_cuda_file(file_path, output_path):
    """
    Process a single CUDA file to insert cudaGridDependencySynchronize() calls.
    
    Args:
        file_path: Path to the original CUDA file
        output_path: Path where the processed file should be written
    
    Returns:
        tuple: (modified, num_kernels_modified)
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return False, 0
    
    original_content = content
    num_kernels_modified = 0
    
    # Pattern to match __global__ kernel definitions
    kernel_pattern = r'((?:template\s*<[^>]*>\s*)?(?:static\s+)?__global__\s+[^{]*?\{)'
    
    def replace_kernel(match):
        nonlocal num_kernels_modified
        kernel_start = match.group(1)
        match_start = match.start()
        
        # Check if this match is inside a comment
        if is_in_comment(content, match_start):
            return kernel_start  # Don't modify commented code
        
        # Find the position right after the opening brace
        brace_pos = kernel_start.rfind('{')
        if brace_pos == -1:
            return kernel_start  # Shouldn't happen, but safety check
        
        # Check if cudaGridDependencySynchronize() is already present in this kernel
        # Find the matching closing brace to get the full kernel body
        kernel_body_start = match.end() - len(kernel_start) + brace_pos + 1
        brace_count = 1
        pos = kernel_body_start
        
        while pos < len(content) and brace_count > 0:
            if content[pos] == '{':
                brace_count += 1
            elif content[pos] == '}':
                brace_count -= 1
            pos += 1
        
        if brace_count == 0:
            # Found the complete kernel body, check for existing sync call
            kernel_body = content[kernel_body_start:pos-1]
            
            # Look for cudaGridDependencySynchronize() calls that are not in comments
            sync_pattern = r'cudaGridDependencySynchronize\s*\(\s*\)\s*;'
            for sync_match in re.finditer(sync_pattern, kernel_body):
                sync_pos = kernel_body_start + sync_match.start()
                if not is_in_comment(content, sync_pos):
                    return kernel_start  # Already has a non-commented sync call, don't modify
        
        # Insert the synchronization call after the opening brace
        before_brace = kernel_start[:brace_pos + 1]
        after_brace = kernel_start[brace_pos + 1:]
        
        # Add the sync call with proper indentation
        sync_call = '\n    cudaGridDependencySynchronize();\n'
        
        num_kernels_modified += 1
        return before_brace + sync_call + after_brace
    
    # Apply the replacement
    modified_content = re.sub(kernel_pattern, replace_kernel, content, flags=re.MULTILINE | re.DOTALL)
    
    # Fix relative includes to prevent duplicate definitions
    # Replace includes that reference the original ggml-cuda directory
    modified_content = re.sub(
        r'#include\s+"(\.\./)*ggml-cuda/',
        r'#include "',
        modified_content
    )
    
    # Check if content was actually modified
    content_modified = modified_content != original_content
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Write the processed content to the output path
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(modified_content)
    except Exception as e:
        print(f"Error writing {output_path}: {e}")
        return False, 0
    
    return content_modified, num_kernels_modified

def copy_and_process_files(source_dir, build_dir, verbose=False):
    """
    Copy CUDA files from source to build directory and process them.
    
    Args:
        source_dir: Source directory containing original CUDA files
        build_dir: Build directory where processed files will be placed
        verbose: Whether to show verbose output
    
    Returns:
        tuple: (total_files_processed, total_files_modified, total_kernels_modified)
    """
    # First, copy all non-CUDA files (like vendors/ directory) to maintain structure
    for root, dirs, files in os.walk(source_dir):
        # Skip hidden directories and files
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        files = [f for f in files if not f.startswith('.')]
        
        for file in files:
            src_path = os.path.join(root, file)
            rel_path = os.path.relpath(src_path, source_dir)
            dst_path = os.path.join(build_dir, rel_path)
            
            # Skip CUDA files for now - we'll process them separately
            if file.endswith(('.cu', '.cuh')):
                continue
                
            # Skip Python scripts and other non-essential files
            if file.endswith(('.py', '.md', '.backup')):
                continue
            
            # Copy other files (like vendors/cuda.h, CMakeLists.txt, etc.)
            os.makedirs(os.path.dirname(dst_path), exist_ok=True)
            shutil.copy2(src_path, dst_path)
            
            if verbose:
                print(f"Copied: {rel_path}")
    
    # Now find and process CUDA files
    cuda_files = find_cuda_files(source_dir)
    
    if not cuda_files:
        print(f"No CUDA files (.cu or .cuh) found in {source_dir}")
        return 0, 0, 0
    
    total_files_processed = 0
    total_files_modified = 0
    total_kernels_modified = 0
    
    for file_path in cuda_files:
        # Calculate relative path from source directory
        rel_path = os.path.relpath(file_path, source_dir)
        output_path = os.path.join(build_dir, rel_path)
        
        # Process the file
        modified, num_kernels = process_cuda_file(file_path, output_path)
        
        total_files_processed += 1
        if modified:
            total_files_modified += 1
            total_kernels_modified += num_kernels
            
            if verbose:
                print(f"Processed: {rel_path} ({num_kernels} kernels modified)")
        elif verbose:
            print(f"Copied: {rel_path} (no modifications needed)")
    
    return total_files_processed, total_files_modified, total_kernels_modified

def main():
    parser = argparse.ArgumentParser(description='Prepare CUDA sources for build with cudaGridDependencySynchronize() calls')
    
    # Support both batch and single-file processing
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--build-dir', '-b',
                       help='Build directory where processed files will be placed (batch mode)')
    group.add_argument('--output-file', '-o',
                       help='Output file path (single-file mode)')
    
    parser.add_argument('--source-dir', '-s', required=True,
                       help='Source directory containing original CUDA files')
    parser.add_argument('--source-file', '-f',
                       help='Single source file to process (single-file mode)')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Show verbose output')
    parser.add_argument('--clean', '-c', action='store_true',
                       help='Clean build directory before processing (batch mode only)')
    
    args = parser.parse_args()
    
    # Convert to absolute paths
    source_dir = os.path.abspath(args.source_dir)
    
    if not os.path.isdir(source_dir):
        print(f"Error: Source directory '{source_dir}' does not exist")
        return 1
    
    # Handle single-file mode
    if args.output_file:
        if not args.source_file:
            print("Error: --source-file is required when using --output-file")
            return 1
        
        source_file = os.path.abspath(args.source_file)
        output_file = os.path.abspath(args.output_file)
        
        if not os.path.isfile(source_file):
            print(f"Error: Source file '{source_file}' does not exist")
            return 1
        
        # Process single file
        modified, num_kernels = process_cuda_file(source_file, output_file)
        
        if args.verbose:
            rel_path = os.path.relpath(source_file, source_dir)
            if modified:
                print(f"Processed: {rel_path} ({num_kernels} kernels modified)")
            else:
                print(f"Copied: {rel_path} (no modifications needed)")
        
        return 0
    
    # Handle batch mode
    build_dir = os.path.abspath(args.build_dir)
    
    if args.clean and os.path.exists(build_dir):
        if args.verbose:
            print(f"Cleaning build directory: {build_dir}")
        shutil.rmtree(build_dir)
    
    # Create build directory if it doesn't exist
    os.makedirs(build_dir, exist_ok=True)
    
    print(f"Processing CUDA files from: {source_dir}")
    print(f"Output directory: {build_dir}")
    
    # Copy and process files
    total_processed, total_modified, total_kernels = copy_and_process_files(
        source_dir, build_dir, args.verbose
    )
    
    print(f"\n=== Summary ===")
    print(f"Files processed: {total_processed}")
    print(f"Files modified: {total_modified}")
    print(f"Kernels modified: {total_kernels}")
    
    if total_modified > 0:
        print(f"\nProcessed CUDA files are ready in: {build_dir}")
    
    return 0

if __name__ == '__main__':
    exit(main())
