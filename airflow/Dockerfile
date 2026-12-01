# Use the current stable Airflow release's slim Python 3.12 image.
FROM apache/airflow:slim-3.4.0-python3.12

# PySpark runs in local mode inside the Airflow task process. Install Java for
# Spark's JVM while keeping Spark out of the existing real-time task path.
USER root
RUN apt-get update \
    && apt-get install --no-install-recommends -y \
        openjdk-17-jre-headless \
        libpostgresql-jdbc-java \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* \
    && java_directory="$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")" \
    && ln -s "$java_directory" /opt/java
ENV JAVA_HOME=/opt/java
USER airflow

COPY requirements.txt /requirements.txt

# Use Airflow's constraints for the Airflow core installation. Those
# constraints pin Kafka provider 2.1.0, so install our newer compatible Kafka
# provider in a second command while keeping Airflow itself pinned.
RUN pip install --no-cache-dir \
    "apache-airflow==3.4.0" \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-3.4.0/constraints-3.12.txt"

RUN pip install --no-cache-dir \
    "apache-airflow==3.4.0" \
    -r /requirements.txt
