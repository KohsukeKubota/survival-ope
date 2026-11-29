param_config_file=$1
config_name=$(basename "$param_config_file" .yaml)
echo "config_name: $config_name"

output_dir="output/${config_name}_results"
mkdir -p "$output_dir"

if [ "$(ls -A $output_dir)" ]; then
    echo "Output directory is not empty. Removing existing files..."
    rm -rf ${output_dir}/*
fi

log_file_name="execution.log"
log_file_path="${output_dir}/${log_file_name}"

echo "" > "$log_file_path"

python src/main_opl.py --config $param_config_file --log-file-name $log_file_name
