{{ config(meta={'export': false}) }}
{% if files_exist(var('warehouse_root') ~ '/ledger_archive/*.parquet') %}
select
    {{ typed_select(prediction_columns(), 'p') }}
from {{ source('warehouse_files', 'ledger_archive') }} as p
{% else %}
{{ empty_typed_relation(prediction_columns()) }}
{% endif %}
