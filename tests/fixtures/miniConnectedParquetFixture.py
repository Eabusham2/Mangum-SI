"""Write two deterministic, disposable typed-dialogue row groups."""

import sys

import pyarrow as pa
import pyarrow.parquet as pq


def main(path: str) -> None:
    message = pa.struct([("role", pa.string()), ("content", pa.string())])
    schema = pa.schema([("messages", pa.list_(message)), ("id", pa.string())])
    rows = [
        {"messages": [{"role": "system", "content": "not learned"},
                      {"role": "user", "content": "u"}, {"role": "assistant", "content": "é!"}],
         "id": "not trained"},
        {"messages": [{"role": "user", "content": "v"}, {"role": "assistant", "content": "水?"}],
         "id": "not trained either"},
    ]
    with open(path, "xb") as file:
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), file, row_group_size=1, compression="snappy")


if __name__ == "__main__":
    main(sys.argv[1])
