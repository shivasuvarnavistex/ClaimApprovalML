Context of Claim: THe context is manufacturer does have an agreement with end customer for the special price and the manufacturer instructs distributors to sell it to end customers for special price and claim the loss wit manuacturer.

Parties: 
    Manufacturer/Supplier/Vendor : who process the claims
    Distributor/Reseller : who submits the cliam
    Endcustomer: who bought the items from distributor and they have an agreement with Manufacturer for special price. 

Data Model:
    header: Submitter details, Claim Amount, Claim Status, Date ec. 
    Items: 
        Invoice details (Sales to endcustomer by Distributor)
        Prodcut related fields
        Quantity , UOM related fields 
        Agreement information 
        Partner 2 : typically end customer sold-to
        Partner 2 : typically end customer ship-to
        Most of the fields have provided fields and determined fields 
    Rejectioncodes: 
        Majority of Validation runs runs at item level and each item can track multiple rejection codes
    Action Codes:
        Actions applied at item level. 


Claim Data model

Claim header: 

FieldID	Field Description	Data Type	Length	Decimals		Values
DONUM	ClaimID	CHAR	10	0	0	
DDATE	ClaimDate	DATS	8	0	0	
CHPTRNR_XM	SubmittedId	SSTRING	128	0	0	
SUBBRANCH_XM	SubmitterBranch	CHAR	10	0	0	
SBAMT	SubmittedAmount	CURR	15	2	0	
SBCUR	SubmittedCurrency	CUKY	5	0	0	
FRDAT	FromDate	DATS	8	0	0	
TODAT	ToDate	DATS	8	0	0	
CLMSTATUS_XM	ClaimStatus	CHAR	2	0	0	New,PartiallyProcessed,Processed, Paid
SUBREF_XM	Reference	SSTRING	128	0	0	
CURCY	Currency	CUKY	5	0	0	
BUSUNIT_XM	BusinessUnit	CHAR	4	0	0	


Claim Items: 

FieldID	Description	Data Type	Length	Decimals		Values
DONUM	ClaimID	CHAR	10	0	0	
ITMNR	ItemNumber	NUMC	6	0	0	
CNTRB	Positive/Return	CHAR	1	0	0	
ITSTS	ItemStatus	CHAR	1	0	0	
NETVL	ClaimValue	CURR	15	2	0	
CURCY	Currency	CUKY	5	0	0	
NETPR	NetPrice	CURR	11	2	0	
ORIGN	Original/Re-submission	CHAR	1	0	0	
REFDC	ReferenceClaim	CHAR	10	0	0	
REFIT	ReferenceItem	NUMC	6	0	0	
DETMTRNR_XM	DeterminedProductID	CHAR	10	0	0	
OVRMTRNR_XM	OverrideProductID	CHAR	10	0	0	
PRDGRP1H_XM	ProductGroup1	CHAR	4	0	0	
PRDGRP4HE_XM	ProductGroup2	CHAR	4	0	0	
QUANTITY_XM	Quantity	QUAN	15	3	0	
PRVUOM_XM	ProvidedUnitofMeasure	SSTRING	20	0	0	
DETUOM_XM	DeterminedUnitofMeasure	UNIT	3	0	0	
OVRUOM_XM	OverrideUnitofMeasure	UNIT	3	0	0	
ITMUN	ItemUnit	UNIT	3	0	0	
REPORTDAT_XM	ReportingDate	DATS	8	0	0	
PTRNR2PRVID_XM	Partner2ProvidedCustomerID	SSTRING	128	0	0	
PTRNR1CUSGRP1_XM	Partner1CustomerGroup1	CHAR	4	0	0	
PTRNR1CUSGRP4_XM	Partner1CustomerGroup2	CHAR	4	0	0	
PTRNR2NAME_XM	Partner2ProvidedName	SSTRING	60	0	0	
PTRNR2CLNAME_XM	Partner2CleansedName	SSTRING	60	0	0	
PTRNR2ADRL1_XM	Partner2ProvidedAddressLine1	SSTRING	128	0	0	
PTRNR2CLADRL1_XM	Partner2CleansedAddressLine1	SSTRING	128	0	0	
PTRNR2ADRL2_XM	Partner2ProvidedAddressLine2	SSTRING	128	0	0	
PTRNR2CLADRL2_XM	Partner2CleansedAddressLine2	SSTRING	128	0	0	
PTRNR2CITY_XM	Partner2ProvidedCity	SSTRING	60	0	0	
PTRNR2CLCITY_XM	Partner2CleansedCity	SSTRING	60	0	0	
PTRNR2COUNTRY_XM	Partner2ProvidedCountry	SSTRING	60	0	0	
PTRNR2CLCOUNTRY_XM	Partner2CleansedCountry	CHAR	3	0	0	
PTRNR2REGION_XM	Partner2ProvidedRegion	SSTRING	60	0	0	
PTRNR2CLREGION_XM	Partner2CleansedRegion	CHAR	3	0	0	
PTRNR2POSTAL_XM	Partner2ProvidedPostalCode	SSTRING	10	0	0	
PTRNR2CLPOSTAL_XM	Partner2CleansedPostalCode	SSTRING	10	0	0	
PTRNR2CLEAN_XM	Partner2CleansedCompleted	CHAR	1	0	0	true/ falase
PTRNR2FINAL_XM	Partner2FinalCustomer	CHAR	10	0	0	
PTRNR2CLCOUNTRY_XM	Partner2CleansedCountry	CHAR	3	0	0	
PTRNR3PRVID_XM	Partner3ProvidedCustomerID	SSTRING	128	0	0	
PTRNR3NAME_XM	Partner3ProvidedName	SSTRING	60	0	0	
PTRNR3CLNAME_XM	Partner3CleansedName	SSTRING	60	0	0	
PTRNR3CUSGRP1_XM	Partner3CustomerGroup1	CHAR	4	0	0	
PTRNR3CUSGRP4_XM	Partner3CustomerGroup2	CHAR	4	0	0	
PTRNR3ADRL1_XM	Partner3ProvidedAddressLine1	SSTRING	128	0	0	
PTRNR3CLADRL1_XM	Partner3CleansedAddressLine1	SSTRING	128	0	0	
PTRNR3ADRL2_XM	Partner3ProvidedAddressLine2	SSTRING	128	0	0	
PTRNR3CLADRL2_XM	Partner3CleansedAddressLine2	SSTRING	128	0	0	
PTRNR3CITY_XM	Partner3ProvidedCity	SSTRING	60	0	0	
PTRNR3CLCITY_XM	Partner3CleansedCity	SSTRING	60	0	0	
PTRNR3COUNTRY_XM	Partner3ProvidedCountry	SSTRING	60	0	0	
PTRNR3CLCOUNTRY_XM	Partner3CleansedCountry	CHAR	3	0	0	
PTRNR3REGION_XM	Partner3ProvidedRegion	SSTRING	60	0	0	
PTRNR3CLREGION_XM	Partner3CleansedRegion	CHAR	3	0	0	
PTRNR3POSTAL_XM	Partner3ProvidedPostalCode	SSTRING	10	0	0	
PTRNR3CLPOSTAL_XM	Partner3CleansedPostalCode	SSTRING	10	0	0	
PTRNR3CLEAN_XM	Partner3CleansingCompleted	CHAR	1	0	0	
PTRNR3FINAL_XM	Partner3FinalCustomer	CHAR	10	0	0	
PRVINVOICEDATE_XM	ProvidedInvoiceDate	SSTRING	20	0	0	
OVRINVOICEDATE_XM	OverrrideInvoiceDate	DATS	8	0	0	
INVOICEDATE_XM	InvoiceDate	DATS	8	0	0	
INVOICITM_XM	InvoiceLineItemNumber	SSTRING	20	0	0	
INVOICNUM_XM	InvoiceNumber	SSTRING	20	0	0	
SHIPDATE_XM	InvoiceShipDate	DATS	8	0	0	
PONUM_XM	InvoicePONumber	SSTRING	20	0	0	
PODATE_XM	InvoicePODate	DATS	8	0	0	
BSDAT	ItemBasisDate	DATS	8	0	0	
CNTRB_XM	Contriubtion	CHAR	1	0	0	A- Sale, B-Return
DBMENUM_XM	PartnerDebitMemo	SSTRING	20	0	0	
EXTIT_XM	PartnerDebitMemoItem	SSTRING	25	0	0	
TRANFIELD1_XM	TransactionGroup1	CHAR	4	0	0	
TRANFIELD2_XM	TransactionGroup2	CHAR	4	0	0	
BUSUNIT_XM	BusinessUnit	CHAR	4	0	0	
PRVPRGRM_XM	ProvidedProgram	SSTRING	40	0	0	
DETPRGRM_XM	DeterminedProgram	CHAR	10	0	0	
PRVAGRMT_XM	ProvidedAgreement	SSTRING	60	0	0	
DETAGRMT_XM	DeterminedAgreement	CHAR	10	0	0	
OVRAGRMT_XM	OverrideAgreement	CHAR	10	0	0	
AGRMT	Agreement	CHAR	10	0	0	
SATRANTYPE_XM	TransactionType	CHAR	4	0	0	
SUBCONPRC_XM	SubmittedContractPrice	DEC	15	2	0	
DISTYPRC_XM	DistributorPurchasePrice	DEC	15	2	0	
SBAMT	SubmittedAmount	CURR	15	2	0	
CLAMT	CalculatedAmount	DEC	24	9	0	
AASTS	AcceptedAmountStatus	CHAR	1	0	0	
OVAMT	OverrideAmount	DEC	24	9	0	
FINCHBAMT_XM	FinalClaimAmount	DEC	15	3	0	
FINCTRPR_XM	CalculatedContractPrice	DEC	15	3	0	
FINWAC_XM	CalculatedDistributorAcquisitionPrice	DEC	15	3	0	
DTDCAG_XM	DeterminedDistributorAcquisitionPrice	CHAR	10	0	0	
ITMTL	ItemToleranceAmount	DEC	24	9	0	
AAAMT	AutoAdjustmentAmount	DEC	24	9	0	
CALCVAR_XM	CalculatedVariance	DEC	15	2	0	




Sample Rejection codes:

No.	Code	Descr.	Detail
1	AA	Contract Number Not Provided By Rebator (Contract Number Missing)	"This code would only be used if a distributor requests a sum
of money but does not have a contract number associated
with the request."
2	BB	Contract Number Referenced Incorrect / Unable To Identify Contract Submitted	"Contract number supplied does not match any valid number
in manufacturer file. This code is used when a distributor
issues its own contract number rather than supply a GPO/IDN
or manufacturer contract number. It may also be used when a
contract number provided by a distributor cannot be validated
against a manufacturer, GPO/IDN, or Group Special Pricing
contract."
3	CC	Contract Referenced Has Expired	"Invoice date after contract expiration date. This code is used
when the contract submitted has expired, was replaced with a
new contract number (not a revision number), and the claim
is applied against the old contract and pricing."
4	DD	Contract Not Yet In Force Or In Effect At Time Of Sale	"Invoice date occurred before contract start date. This code is
used when a contract has been replaced by a new contract
number that has not yet gone into effect. The rebate should
be processed against the contract that was in effect at the
time of the sale date."
5	KK	Product Not Covered On Contract	"Product for this chargeback not covered on this contract.
Used when the item in question is not on the contract
referenced. Or when the item is included in the “Group”
portfolio but not on the contract requested (i.e., A distributor
supplies contract 123XXX1 for an item that is part of the
group portfolio but item is on contract 123XXX2)."
6	LL	Product Expired From Contract Referenced	"This is code is used when a product is dropped from contract
before invoice date."
7	MM	Product Not Yet Eligible	"Invoice date precedes date of inclusion of product on this
contract."
8	OO	Distributor Not Covered /Authorized To Distribute By GPO/IDN	"Manufacturer has no record of inclusion of this distributor on
this contract. National Accounts should be contacted to verify
if the distributor can be added as a rebator prior to using this
code."
9	PP	Distributor Authorization Expired	Distributor dropped from this contract; expired by GPO/IDN or manufacturer.
10	QQ	Distributor Not Yet Eligible	"Invoice date precedes date of inclusion of this distributor on
this contract. The distributor authorization by GPO/IDN or manufacturer is not in effect on claim date."
11	FF	Customer Not Covered On Contract / ID Does Not Exist in GPO Roster	"Manufacturer has no record of this customer location or ID on
the submitted contract. This code is used when a distributor
requests a rebate for a facility that is not listed on the current
“GPO/IDN or Group Special Pricing Membership” contract"
12	GG	Customer GPO/IDN Membership Expired	"Customer dropped from contract before invoice date. This
code is used when a facility is no longer part of the GPO/IDN
or Group Special Pricing for which the rebate request was
submitted. Please verify the latest uploaded membership
prior to using this code."
13	HH	Customer Not Yet Eligible For Contract Referenced	"Invoice or claim date precedes inclusion of customer on
contract. This code is used when a distributor requests a
rebate for a facility that is not listed on the current “GPO
Membership”."
14	II	"Customer Number,
Referenced ID, Or Address Missing"	"This code is used when a customer’s number, referenced ID,
or name/address required to identify customer is missing."
15	JJ	"Customer Number,
Referenced ID, Or Address Invalid"	"This code is used when a manufacturer is unable to validate a
customer’s number, referenced ID, or the customer’s name/
address is invalid."
16	A2	Line Item Too Old	"Invoice date ineligible for claim submission, under terms
predetermined by manufacturer and distributor."
17	CT	Unauthorized Class of Trade /Invalid end customer Class of Trade	"For example end
customer is Distributor or Reseller; or non-Government
customer for Government Contract; or Retail customer for
GPO contract."
18	EE	Invoice Date Missing Or Invalid	Invoice date for chargeback claim not supplied or invalid.
19	RI	Invalid Resubmit Number 	Resubmit number does not match denial debit memo, invoice number, or most recent resubmit number assigned.
20	XD	Distributor Invalid / ID Does Not Exist	"Distributor is not eligible to participate in chargeback
program. Distributor’s ID is invalid or does not exist in
manufacturer’s authorization file. Only used when the
distributor is the end-customer."
21	YY	"Duplicate Chargeback
Request/Transaction"	"Manufacturer has record of previous claim by distributor on
this invoice. This code is used when the end-user/invoice/
item/quantity and date are the same for both lines."
22	A3	Quantity Invalid - Free Goods	"No record of charge for distributor’s purchase of item
referenced in claim."
23	A5	"Minimum Order Quantity Not
Met"	"Minimum order charges not applicable to traced sales/rebate
calculation. Used when a distributor requests a sum of money
for a minimum order charge, or contract terms outline
minimum quantity requirements for item associated with
claim."
24	PB	"Payback - Distributor (No
Rebate Dollars Calculated)"	"This code is used for paybacks of previous chargeback/rebate
discrepancy balances from Distributor to Manufacturer
"
25	TA	Tolerance Adjustment	"This code is used when the rebate issued is greater than or
less than the rebate requested (either due to rounding or a
lack of information to confirm if it is an acquisition cost error or a contract cost error)."
26	NN	Product Number Missing Or Invalid	"Product number not submitted or unable to identify. This
code would only be used if a distributor requests a sum of
money and supplies a contract number, but either supplies an
invalid number or fails to supply an item number with the
request."
27	RR	Reported Quantity/Selling UOM Invalid Or Not Supplied	"Quantity on invoice invalid or not supplied as required. This
code is used when a distributor supplies any unit of measure
other than the selling standard, if unable to determine what
the cross-reference unit of measure should be."
28	XP	Incorrect Price For UOM Used 	"when the actual unit of measure submitted on the
chargeback (e.g., EA) does not correlate with what the
manufacturer has listed for the EA price of that item."
29	SS	Contract Price Missing Or Incorrect	"Contract unit price not supplied or incorrect. This code is
used when the extended contract price divided by the
quantity does not match the unit contract price."
30	UU	"Unit Cost Missing Or Incorrect
/ Acquisition Price Reported Incorrect"	"Unit cost missing or incorrect. This code is used when the
extended sold to end user price divided by the quantity does
not match the price to the distributor."
31	ID	Price List Date Invalid 	"This code is used when a distributor’s reported purchasing
price/cost is not in effect on invoice date."
32	NR	No Rebate/Zero Dollar Rebate 	"Distributor acquisition price equal to or less than contract
price. This code is used when the contract price is higher than the acquisition price."
33	QP	"Quantity And Price Reported
Are Negative"	Used when item quantity and price reported are negative.
34	TT	Contract Price Inserted Or Corrected	Contract price was missing or incorrect, but was adjusted to be correct. This code is used when the extended contract price divided by the quantity does not match the unit contract price.
35	VV	Unit Cost Inserted Or Corrected	"Unit cost was missing or incorrect, but was adjusted to be
correct. This code is used when the extended sold to end
user price divided by the quantity does not match the price to
the distributor."
            


Plase analyze it thoroughly and prepare sample data for header, items and rejection codes on item.please prepare the examples in Medical device industry. 

Could you please reprepare the plan for Claim Approval ML model 


** New Instruction set -  1 
    We do need following fields on Claim items - Prediction can suggest an action code with an explanation and if the   confidence score is more than 95% then we would like to apply the action and set the prediction status as "Auto Applied", if not it only predicts and Escalates to Manual Review.

    predicted_action_code   - 
    prediction_confidence_score
    Prediction_explanation 
    prediction_status  ( Auto Applied, Escalated for Manual Review )
