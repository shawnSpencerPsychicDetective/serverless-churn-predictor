# Use standard Python 3.9
FROM python:3.9

# Set the working directory inside the container
WORKDIR /code

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade -r requirements.txt

# Copy the code and model
COPY app.py .
COPY model.pkl .

# Create a writable directory for permission safety
RUN chmod 777 /code

# Start the server on port 7860 (Hugging Face's default port)
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]