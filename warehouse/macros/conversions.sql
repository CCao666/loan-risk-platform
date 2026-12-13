{% macro loan_number(field) -%}
    case when {{ field }} ~ '[0-9]'
        then regexp_replace({{ field }}, '[^0-9.-]', '', 'g')::double precision
    end
{%- endmacro %}

{% macro loan_month(field) -%}
    case when {{ field }} ~ '^[A-Za-z]{3}-[0-9]{4}$'
        then to_date({{ field }}, 'Mon-YYYY')
    end
{%- endmacro %}
